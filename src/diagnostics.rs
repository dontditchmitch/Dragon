use anyhow::Result;
use std::{fs, path::Path};
use tracing_appender::rolling;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

pub fn initialize(log_dir: &Path) -> Result<tracing_appender::non_blocking::WorkerGuard> {
    fs::create_dir_all(log_dir)?;
    let appender = rolling::daily(log_dir, "dragon.log");
    let (writer, guard) = tracing_appender::non_blocking(appender);
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .with(tracing_subscriber::fmt::layer().with_writer(writer).with_ansi(false))
        .init();

    let crash_dir = log_dir.to_path_buf();
    std::panic::set_hook(Box::new(move |info| {
        let stamp = chrono::Utc::now().format("%Y%m%d-%H%M%S");
        let report = format!("Dragon crash report\\nTime: {}\\nPanic: {}\\n", chrono::Utc::now().to_rfc3339(), info);
        let _ = fs::write(crash_dir.join(format!("crash-{stamp}.txt")), report);
        eprintln!("{info}");
    }));
    Ok(guard)
}
