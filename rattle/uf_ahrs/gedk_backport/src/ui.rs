use gedk::prelude::*;

/// Minimal headless-safe GEDK view reporting active `uf_ahrs` filter configuration.
pub struct UfAhrsView {
    pub backend: &'static str,
    pub active_filter: &'static str,
    pub mode: &'static str,
    pub sample_rate_hz: f32,
    pub frames: usize,
}

impl Default for UfAhrsView {
    fn default() -> Self {
        Self {
            backend: "rust",
            active_filter: "vqf",
            mode: "9d",
            sample_rate_hz: 100.0,
            frames: 50_000,
        }
    }
}

impl Render for UfAhrsView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(format!(
            "uf_ahrs [{}] filter={} mode={} f32 fs={:.1}Hz N={}",
            self.backend, self.active_filter, self.mode, self.sample_rate_hz, self.frames,
        ))
    }
}
