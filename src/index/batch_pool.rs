//! Multi-endpoint batch embedding pool with health tracking and periodic recovery probing.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use tokio::time::Instant;

use crate::embed::{EmbeddingClient, ProviderTestResult};
use crate::error::{Result, ZimtoniteError};

/// State for a single batch embedding endpoint in [`BatchEndpointPool`].
pub struct BatchEndpoint {
    /// Endpoint base URL.
    pub url: String,
    /// Client bound to this endpoint URL.
    pub client: Arc<dyn EmbeddingClient>,
    /// True while the endpoint is accepting batches.
    pub healthy: bool,
    /// Number of batches currently in flight to this endpoint.
    pub in_flight: usize,
    /// Total batches completed by this endpoint.
    pub completed_batches: u64,
    /// Next instant at which a `Down` endpoint should be probed.
    pub next_probe_at: Option<Instant>,
    /// Most recent error message when marked down.
    pub last_error: Option<String>,
}

impl fmt::Debug for BatchEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchEndpoint")
            .field("url", &self.url)
            .field("healthy", &self.healthy)
            .field("in_flight", &self.in_flight)
            .field("completed_batches", &self.completed_batches)
            .field("next_probe_at", &self.next_probe_at)
            .field("last_error", &self.last_error)
            .finish()
    }
}

/// Distributes Stage 3 embedding batches across one or more external endpoints.
#[derive(Debug)]
pub struct BatchEndpointPool {
    endpoints: Vec<BatchEndpoint>,
    probe_interval: Duration,
    max_in_flight_per_endpoint: usize,
    rr_cursor: usize,
}

impl BatchEndpointPool {
    /// Creates a pool from `(url, client)` pairs. All endpoints start healthy.
    pub fn new(
        clients: Vec<(String, Arc<dyn EmbeddingClient>)>,
        probe_interval: Duration,
    ) -> Result<Self> {
        if clients.is_empty() {
            return Err(ZimtoniteError::Config(
                "at least one batch embedding endpoint URL is required".to_string(),
            ));
        }

        let endpoints = clients
            .into_iter()
            .map(|(url, client)| BatchEndpoint {
                url,
                client,
                healthy: true,
                in_flight: 0,
                completed_batches: 0,
                next_probe_at: None,
                last_error: None,
            })
            .collect();

        Ok(Self {
            endpoints,
            probe_interval: probe_interval.max(Duration::from_millis(5)),
            max_in_flight_per_endpoint: 1,
            rr_cursor: 0,
        })
    }

    /// Total number of configured endpoints.
    pub fn endpoint_count(&self) -> usize {
        self.endpoints.len()
    }

    /// Number of endpoints currently marked healthy.
    pub fn healthy_count(&self) -> usize {
        self.endpoints.iter().filter(|e| e.healthy).count()
    }

    /// Total number of batches currently in flight across all endpoints.
    pub fn total_in_flight(&self) -> usize {
        self.endpoints.iter().map(|e| e.in_flight).sum()
    }

    /// Snapshot of per-endpoint `(url, completed_batches, healthy)` for metrics/logging.
    pub fn summary(&self) -> Vec<(String, u64, bool)> {
        self.endpoints
            .iter()
            .map(|e| (e.url.clone(), e.completed_batches, e.healthy))
            .collect()
    }

    /// Picks the next healthy endpoint with available concurrency capacity,
    /// rotating round-robin so load spreads evenly across all online servers.
    pub fn acquire_idle_healthy(&mut self) -> Option<(usize, String, Arc<dyn EmbeddingClient>)> {
        let len = self.endpoints.len();
        for offset in 0..len {
            let idx = (self.rr_cursor + offset) % len;
            let ep = &mut self.endpoints[idx];
            if ep.healthy && ep.in_flight < self.max_in_flight_per_endpoint {
                ep.in_flight += 1;
                self.rr_cursor = (idx + 1) % len;
                return Some((idx, ep.url.clone(), Arc::clone(&ep.client)));
            }
        }
        None
    }

    /// Marks an in-flight batch on `idx` as finished successfully.
    pub fn release_success(&mut self, idx: usize) {
        if let Some(ep) = self.endpoints.get_mut(idx) {
            ep.in_flight = ep.in_flight.saturating_sub(1);
            ep.completed_batches += 1;
            ep.healthy = true;
            ep.next_probe_at = None;
            ep.last_error = None;
        }
    }

    /// Marks an in-flight batch on `idx` as failed without taking the endpoint down
    /// (e.g. non-availability error or cancellation).
    pub fn release_only(&mut self, idx: usize) {
        if let Some(ep) = self.endpoints.get_mut(idx) {
            ep.in_flight = ep.in_flight.saturating_sub(1);
        }
    }

    /// Marks endpoint `idx` down for `probe_interval` after an availability failure.
    pub fn mark_down(&mut self, idx: usize, error: impl Into<String>) {
        if let Some(ep) = self.endpoints.get_mut(idx) {
            ep.in_flight = ep.in_flight.saturating_sub(1);
            ep.healthy = false;
            ep.next_probe_at = Some(Instant::now() + self.probe_interval);
            ep.last_error = Some(error.into());
        }
    }

    /// Returns the earliest `next_probe_at` across all currently down endpoints.
    pub fn earliest_probe_deadline(&self) -> Option<Instant> {
        self.endpoints
            .iter()
            .filter(|e| !e.healthy)
            .filter_map(|e| e.next_probe_at)
            .min()
    }

    /// Probes any down endpoints whose `next_probe_at` deadline has elapsed.
    ///
    /// Returns `(endpoint_idx, url, recovered)` for each probed endpoint.
    pub async fn probe_due_endpoints(
        &mut self,
    ) -> Vec<(usize, String, Result<ProviderTestResult>)> {
        let now = Instant::now();
        let due: Vec<(usize, String, Arc<dyn EmbeddingClient>)> = self
            .endpoints
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.healthy && e.next_probe_at.is_some_and(|t| t <= now))
            .map(|(i, e)| (i, e.url.clone(), Arc::clone(&e.client)))
            .collect();

        if due.is_empty() {
            return Vec::new();
        }

        let mut futs = Vec::with_capacity(due.len());
        for (idx, url, client) in due {
            futs.push(async move {
                let res = client.test_connection().await;
                (idx, url, res)
            });
        }

        let results = futures::future::join_all(futs).await;
        for (idx, _url, res) in &results {
            if let Some(ep) = self.endpoints.get_mut(*idx) {
                match res {
                    Ok(test_res) if test_res.reachable => {
                        ep.healthy = true;
                        ep.next_probe_at = None;
                        ep.last_error = None;
                    }
                    Ok(_) => {
                        ep.next_probe_at = Some(Instant::now() + self.probe_interval);
                        ep.last_error = Some("probe reported endpoint unreachable".to_string());
                    }
                    Err(err) => {
                        ep.next_probe_at = Some(Instant::now() + self.probe_interval);
                        ep.last_error = Some(err.to_string());
                    }
                }
            }
        }
        results
    }
}
