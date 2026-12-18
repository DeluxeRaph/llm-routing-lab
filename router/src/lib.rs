use nalgebra::DMatrix;
use regex::Regex;
use std::collections::{BTreeSet, HashSet};
use std::sync::LazyLock;

static TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z]+|\d+|[=+*/]").unwrap());

fn tokens(prompt: &str) -> HashSet<String> {
    TOKEN
        .find_iter(&prompt.to_lowercase())
        .map(|token| token.as_str().to_owned())
        .collect()
}

pub struct Router {
    routes: Vec<String>,
    vocabulary: Vec<String>,
    weights: DMatrix<f64>,
}

impl Router {
    pub fn fit(training: Vec<(String, Vec<String>)>, ridge: f64) -> Result<Self, &'static str> {
        if !ridge.is_finite() || ridge <= 0.0 {
            return Err("ridge must be finite and positive");
        }
        let mut routes = Vec::new();
        let mut examples = Vec::new();
        let mut vocabulary = BTreeSet::new();
        for (route, prompts) in training {
            let index = routes.len();
            routes.push(route);
            for prompt in prompts {
                let features = tokens(&prompt);
                vocabulary.extend(features.iter().cloned());
                examples.push((index, features));
            }
        }
        if examples.is_empty() {
            return Err("at least one training prompt is required");
        }

        let vocabulary: Vec<_> = vocabulary.into_iter().collect();
        let columns = vocabulary.len() + 1;
        let inputs = DMatrix::from_fn(examples.len(), columns, |row, col| {
            f64::from(col == vocabulary.len() || examples[row].1.contains(&vocabulary[col]))
        });
        let targets = DMatrix::from_fn(examples.len(), routes.len(), |row, col| {
            f64::from(examples[row].0 == col)
        });
        let transpose = inputs.transpose();
        let normal = &transpose * inputs + DMatrix::identity(columns, columns) * ridge;
        let weights = normal
            .lu()
            .solve(&(transpose * targets))
            .ok_or("ridge fit could not be solved")?;

        Ok(Self {
            routes,
            vocabulary,
            weights,
        })
    }

    fn scores(&self, prompt: &str) -> Vec<f64> {
        let features = tokens(prompt);
        let mut scores: Vec<_> = self
            .weights
            .row(self.vocabulary.len())
            .iter()
            .copied()
            .collect();
        for (index, token) in self.vocabulary.iter().enumerate() {
            if features.contains(token) {
                for (route, score) in scores.iter_mut().enumerate() {
                    *score += self.weights[(index, route)];
                }
            }
        }
        scores
    }

    /// Best first, preserving training order for tied scores.
    pub fn ranked(&self, prompt: &str) -> Vec<&str> {
        let scores = self.scores(prompt);
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order.into_iter().map(|i| self.routes[i].as_str()).collect()
    }

    pub fn predict(&self, prompt: &str) -> &str {
        let scores = self.scores(prompt);
        let mut best = 0;
        for index in 1..scores.len() {
            if scores[index] > scores[best] {
                best = index;
            }
        }
        &self.routes[best]
    }
}

#[cfg(test)]
mod tests {
    use super::Router;

    #[test]
    fn ranking_preserves_ties_and_supports_failover() {
        let router = Router::fit(
            vec![
                ("primary".into(), vec!["compile".into()]),
                ("backup".into(), vec!["compile".into()]),
                ("other".into(), vec!["translate".into()]),
            ],
            0.01,
        )
        .unwrap();
        assert_eq!(router.ranked("compile"), ["primary", "backup", "other"]);
        for prompt in ["compile", "translate", "unknown"] {
            assert_eq!(router.ranked(prompt)[0], router.predict(prompt));
        }
    }
}
