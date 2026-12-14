use super::state::AppState;
use crate::stats::SharedStats;
use axum::{
    body::Body,
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use std::{
    future::Future,
    pin::Pin,
    sync::{atomic::Ordering, Arc},
    task::{Context, Poll},
};

struct Activity(SharedStats);

impl Activity {
    fn start(stats: &SharedStats) -> Self {
        stats.active_requests.fetch_add(1, Ordering::Relaxed);
        Self(stats.clone())
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        self.0.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

// Keep activity tied to the handler future and response body, including when
// the client disconnects before any terminal stream callback can run.
pub(super) async fn track_generation(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    track_response(&state.stats, next.run(request)).await
}

pub(super) async fn track_response(
    stats: &SharedStats,
    response: impl Future<Output = Response>,
) -> Response {
    let activity = Activity::start(stats);
    let (parts, body) = response.await.into_parts();
    if body.is_end_stream() {
        return Response::from_parts(parts, body);
    }
    Response::from_parts(
        parts,
        Body::new(ActiveBody {
            body,
            activity: Some(activity),
        }),
    )
}

struct ActiveBody {
    body: Body,
    activity: Option<Activity>,
}

impl HttpBody for ActiveBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(cx);
        if matches!(frame, Poll::Ready(None | Some(Err(_)))) || self.body.is_end_stream() {
            self.activity.take();
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}
