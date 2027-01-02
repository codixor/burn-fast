//! One multi-turn session. The caller explicitly selects the card and provides the BPK.
use anyhow::{Context, Result, ensure};
use burn_fast_minicpm::{Checkpoint, polaris::Session};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args.next().context("expected MODEL.bpk INDEX UUID CACHE_MiB")?;
    let index = args.next().context("expected Vulkan index")?.parse()?;
    let uuid = args.next().context("expected device UUID")?;
    let cap = args.next().context("expected cache limit")?.parse::<usize>()?;
    let bytes = cap.checked_mul(1 << 20).context("cache limit overflow")?;
    ensure!(args.next().is_none(), "unexpected arguments");
    let mut session = Session::open(Checkpoint::open_protected(model)?, index, &uuid, bytes)?;
    for question in ["What is the capital of France?", "اكتب اسم المدينة بالعربية."] {
        println!("{}", session.reply(question)?);
        eprintln!("{}", session.snapshot());
    }
    session.clear();
    session.finish()
}
