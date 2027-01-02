//! One explicit CUDA device. Running this example loads the checkpoint and performs inference.
use anyhow::{Context, Result, ensure};
use burn_fast_minicpm::{Checkpoint, cuda::Session};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let file = args.next().context("expected MODEL.bpk")?;
    let index = args.next().context("expected CUDA index")?.to_string_lossy().parse()?;
    let uuid =
        args.next().context("expected full GPU UUID")?.into_string().map_err(|_| anyhow::anyhow!("invalid UUID"))?;
    ensure!(args.next().is_none(), "unexpected arguments");

    let mut session = Session::load(Checkpoint::open_protected(file)?, index, &uuid)?;
    for prompt in ["What is the capital of France?", "اكتب اسم المدينة بالعربية."] {
        println!("{}", session.reply(prompt, 128)?);
        eprintln!("{}", session.snapshot());
    }
    session.finish()
}
