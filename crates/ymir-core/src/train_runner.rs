//! Training jobs this node carries on by itself (training plan P3b, `[train] auto_resume`).
//!
//! With `auto_resume` on, `ymird` watches the synced job board and resumes, in-process, a job
//! nobody is running: queued past its back-off, or running under a lease that lapsed past the
//! job's takeover wait. `ymird` then owns the claim, the reservation and the trainer, so the run
//! doesn't hang on a `ymirctl` staying up. Every check `ymirctl train resume` makes applies
//! ([`train_job::check_resumable`], the job's needs, the GPU lock, the sole-server check), all
//! before the claim, so a node that can't take a job spends none of its attempts.
//!
//! So that a node that drops off and comes back (a flapping link) doesn't burn a job's attempts:
//! a lapsed lease, or a new job nobody claimed, is only taken `auto_resume_after_secs` later (on top
//! of the job's takeover wait); a job this node tried and failed waits that long again, doubled
//! each time, up to 6 hours; and the runner never takes a job's last attempt, which is left for a
//! person (`ymirctl train resume JOB`). One job at a time.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use tokio::sync::watch;

use crate::train_board::BoardJobStore;
use crate::train_job::{self, Ctx, JobRecord, JobState, TrainJob};
use crate::{NodeConfig, Paths};

/// How often the board is looked at besides its changes.
const TICK: Duration = Duration::from_secs(5);
/// The longest this node waits before trying a job it failed again.
const MAX_BACKOFF_MS: u64 = 6 * 3600 * 1000;
/// The shortest back-off after a failure, whatever `auto_resume_after_secs` says.
const MIN_BACKOFF_MS: u64 = 5_000;

/// Whether `job` is one the runner may pick up at `now_ms`, before the checks that need this node's
/// trainer and hardware. `after_ms`: the extra wait after a lapse or an unclaimed post.
pub fn due(job: &JobRecord<TrainJob>, now_ms: u64, after_ms: u64) -> bool {
    // The last attempt is left for a person.
    if job.attempts.saturating_add(1) >= job.policy.max_attempts {
        return false;
    }
    match job.state {
        // Just posted: its poster's `train run --job` is about to claim it.
        JobState::Queued if job.attempts == 0 => now_ms >= job.created_ms.saturating_add(after_ms).max(job.not_before_ms),
        JobState::Queued => now_ms >= job.not_before_ms,
        JobState::Running => {
            job.lease.as_ref().is_none_or(|l| now_ms >= l.expires_ms.saturating_add(job.policy.takeover_after_ms).saturating_add(after_ms))
        }
        _ => false,
    }
}

/// The back-off after the `fails` th failure of this node on a job.
pub fn backoff_ms(after_ms: u64, fails: u32) -> u64 {
    after_ms.max(MIN_BACKOFF_MS).saturating_mul(1u64 << fails.saturating_sub(1).min(20)).min(MAX_BACKOFF_MS)
}

/// Watches the board and carries on due jobs until `stop`. Spawned by `ymird` when
/// `[train] auto_resume` is on and it has the model role and the synced board; aborting it (at
/// shutdown) kills the trainer and lets the claim go.
pub async fn run(paths: Paths, cfg: NodeConfig, board: Arc<BoardJobStore>, ctx: Ctx, mut stop: watch::Receiver<bool>) {
    let after_ms = cfg.train.auto_resume_after_secs().saturating_mul(1000);
    let mut changes = Some(Box::pin(board.watch(Duration::from_secs(cfg.network.sync_secs.clamp(1, 5)))));
    // This node's own failures per job: (failures, not before).
    let mut failed: HashMap<String, (u32, u64)> = HashMap::new();
    tracing::info!("training jobs: carrying on stalled jobs by itself ([train] auto_resume)");
    loop {
        tokio::select! {
            _ = stop.wait_for(|s| *s) => return,
            c = async {
                match changes.as_mut() {
                    Some(s) => s.next().await,
                    None => std::future::pending().await,
                }
            } => if c.is_none() { changes = None },
            _ = tokio::time::sleep(TICK) => {}
        }
        let now = crate::train::train_now();
        let jobs = match ctx.store.list() {
            Ok(j) => j,
            Err(e) => {
                tracing::warn!("training jobs: listing the board: {e:#}");
                continue;
            }
        };
        let mut due: Vec<_> =
            jobs.into_iter().filter(|j| due(j, now, after_ms) && failed.get(&j.id).is_none_or(|(_, until)| now >= *until)).collect();
        due.sort_by_key(|j| j.created_ms);
        let Some(job) = due.into_iter().next() else { continue };
        tracing::info!(job = %job.id, state = %job.state, attempts = job.attempts, "training jobs: carrying on a job nobody is running");
        let mut cancel = std::pin::pin!(std::future::pending::<()>());
        let r = train_job::resume(&paths, &cfg, &ctx, &job.id, false, false, &mut cancel, &mut |u| tracing::debug!(job = %job.id, "{u:?}")).await;
        match r {
            Ok(rec) => {
                failed.remove(&job.id);
                tracing::info!(job = %job.id, run = %rec.id, "training jobs: done");
            }
            Err(e) => {
                let n = failed.get(&job.id).map_or(0, |(n, _)| *n) + 1;
                let wait = backoff_ms(after_ms, n);
                failed.insert(job.id.clone(), (n, crate::train::train_now().saturating_add(wait)));
                tracing::warn!(job = %job.id, "training jobs: not carried on here ({e:#}); next try in {} s at the earliest", wait / 1000);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train_job::{JobPolicy, LeaseInfo};

    fn job(state: JobState, attempts: u32) -> JobRecord<TrainJob> {
        JobRecord {
            id: "j".into(),
            kind: train_job::JOB_KIND.into(),
            owner: "o".into(),
            base_revision: None,
            dataset: String::new(),
            payload: TrainJob {
                base: "alpha".into(),
                base_revision: None,
                from: None,
                dataset_name: String::new(),
                dataset_sha256: String::new(),
                manifest_sha256: String::new(),
                dataset_root: String::new(),
                adapter_id: String::new(),
                hyper: Default::default(),
                trainer_build: String::new(),
                trainer_interface: 2,
                allow_unknown_license: false,
                needs: Default::default(),
            },
            state,
            lease: None,
            checkpoint: None,
            attempts,
            policy: JobPolicy { max_attempts: 3, takeover_after_ms: 1_000, ..Default::default() },
            failure: None,
            result: None,
            created_ms: 100,
            updated_ms: 100,
            not_before_ms: 0,
        }
    }

    #[test]
    fn a_new_job_is_left_to_its_poster_for_a_while() {
        let j = job(JobState::Queued, 0);
        assert!(!due(&j, 100, 500));
        assert!(due(&j, 600, 500));
    }

    #[test]
    fn a_retry_waits_for_its_back_off() {
        let mut j = job(JobState::Queued, 1);
        j.not_before_ms = 1_000;
        assert!(!due(&j, 999, 0));
        assert!(due(&j, 1_000, 0));
    }

    #[test]
    fn a_lapse_is_taken_after_the_takeover_wait_and_the_grace() {
        let mut j = job(JobState::Running, 1);
        j.lease = Some(LeaseInfo { holder: "h".into(), term: 1, expires_ms: 1_000 });
        assert!(!due(&j, 1_000, 500), "the lease only just lapsed");
        assert!(!due(&j, 2_000, 500), "past the takeover wait, not the grace");
        assert!(due(&j, 2_500, 500));
    }

    #[test]
    fn the_last_attempt_and_settled_jobs_are_left_alone() {
        assert!(!due(&job(JobState::Queued, 2), u64::MAX, 0), "the last of 3 attempts is a person's");
        for s in [JobState::Paused, JobState::Failed, JobState::Done, JobState::Cancelled] {
            assert!(!due(&job(s, 0), u64::MAX, 0), "{s}");
        }
    }

    #[test]
    fn back_off_doubles_up_to_a_cap() {
        assert_eq!(backoff_ms(60_000, 1), 60_000);
        assert_eq!(backoff_ms(60_000, 2), 120_000);
        assert_eq!(backoff_ms(60_000, 3), 240_000);
        assert_eq!(backoff_ms(0, 1), MIN_BACKOFF_MS);
        assert_eq!(backoff_ms(60_000, 40), MAX_BACKOFF_MS);
    }
}
