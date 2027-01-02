//! Auto-select one hardware Vulkan GPU. This example runs inference.
use anyhow::{Context, Result, ensure};
use burn_fast_minicpm::{Checkpoint, vulkan::Session};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().context("expected MODEL.bpk")?;
    ensure!(args.next().is_none(), "unexpected arguments");
    // No user-imposed cap. The driver budget and 10% floor still apply.
    let mut session = Session::auto(Checkpoint::open_protected(path)?, usize::MAX)?;
    let gpu = session.adapter();
    eprintln!("GPU {} {} {:?}", gpu.index, gpu.name, gpu.profile);
    for question in ["What is the capital of France?", "اكتب اسم المدينة بالعربية."] {
        println!("{}", session.reply(question)?);
        eprintln!("{}", session.snapshot());
    }
    session.finish()
}
