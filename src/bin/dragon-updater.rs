//! Independent bootstrap updater for Dragon.
//! Usage: dragon-updater --apply <dragon-pid> <installed> <verified-staged> <rollback>
//! Keep this binary beside Dragon; application updates never replace the updater.
use anyhow::{bail, Context, Result};
use std::{env, fs, path::Path, process::{Command, ExitCode}, thread, time::{Duration, Instant}};

fn main() -> ExitCode {
    match run() { Ok(()) => ExitCode::SUCCESS, Err(e) => { eprintln!("Dragon updater: {e:#}"); ExitCode::FAILURE } }
}
fn run() -> Result<()> {
    let a: Vec<String> = env::args().collect();
    if a.len()!=6 || a[1]!="--apply" { bail!("usage: dragon-updater --apply <pid> <installed> <staged> <rollback>"); }
    let pid:u32=a[2].parse().context("invalid Dragon process id")?;
    apply(pid,Path::new(&a[3]),Path::new(&a[4]),Path::new(&a[5]))
}
fn apply(pid:u32, installed:&Path, staged:&Path, rollback:&Path)->Result<()> {
    anyhow::ensure!(installed.is_absolute() && staged.is_absolute() && rollback.is_absolute(),"update paths must be absolute");
    let parent=installed.parent().context("installed executable has no parent")?;
    anyhow::ensure!(staged.parent()==Some(parent) && rollback.parent()==Some(parent),"staged and rollback files must be beside installed executable");
    anyhow::ensure!(installed!=staged && installed!=rollback && staged!=rollback,"update paths must be distinct");
    anyhow::ensure!(staged.is_file() && fs::metadata(staged)?.len()>0,"verified staged executable is missing or empty");
    anyhow::ensure!(installed.is_file(),"installed Dragon executable is missing");
    wait_for_exit(pid,Duration::from_secs(120))?;
    if rollback.exists(){fs::remove_file(rollback).context("remove stale rollback executable")?;}
    fs::rename(installed,rollback).context("preserve previous Dragon executable")?;
    if let Err(e)=fs::rename(staged,installed){let _=fs::rename(rollback,installed);return Err(e).context("activate staged executable");}
    let mut child=match Command::new(installed).spawn(){Ok(c)=>c,Err(e)=>{restore(installed,rollback)?;bail!("new version failed to start; previous version restored: {e}");}};
    thread::sleep(Duration::from_secs(8));
    if let Some(status)=child.try_wait().context("check new Dragon startup")? {
        restore(installed,rollback)?;
        Command::new(installed).spawn().context("restart restored Dragon")?;
        bail!("new Dragon exited during startup ({status}); previous version restored and restarted");
    }
    // Retain rollback until Dragon adds an explicit startup-health acknowledgement.
    Ok(())
}
fn restore(installed:&Path,rollback:&Path)->Result<()> {
    let failed=installed.with_extension("failed-update");
    if failed.exists(){fs::remove_file(&failed)?;}
    fs::rename(installed,&failed).context("preserve failed executable")?;
    fs::rename(rollback,installed).context("restore previous executable")?;
    let _=fs::remove_file(failed); Ok(())
}
fn wait_for_exit(pid:u32,timeout:Duration)->Result<()> {
    let start=Instant::now();
    while start.elapsed()<timeout {if !process_is_running(pid)?{return Ok(());} thread::sleep(Duration::from_millis(250));}
    bail!("Dragon process {pid} did not exit before updater timeout")
}
#[cfg(windows)]
fn process_is_running(pid:u32)->Result<bool>{
    let o=Command::new("tasklist").args(["/FI",&format!("PID eq {pid}"),"/NH"]).output().context("query Windows process list")?;
    let t=String::from_utf8_lossy(&o.stdout); Ok(o.status.success() && t.lines().any(|l|l.contains(&pid.to_string())))
}
#[cfg(unix)]
fn process_is_running(pid:u32)->Result<bool>{
    Ok(Command::new("kill").args(["-0",&pid.to_string()]).status().context("query process status")?.success())
}
#[cfg(test)]
mod tests { use super::*; #[test] fn rejects_non_sibling_paths(){assert!(apply(0,Path::new("/tmp/dragon"),Path::new("/other/staged"),Path::new("/tmp/rollback")).is_err());} }
