use anyhow::{Context, Result, bail, ensure};
use burn_fast_minicpm::Checkpoint;
fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().context("usage: burn-fast-minicpm devices | MODEL.bpk inspect | tokens | chat auto [CACHE_MiB] | chat INDEX UUID CACHE_MiB")?;
    #[cfg(any(feature = "gpu", feature = "polaris"))]
    if path == "devices" {
        ensure!(args.next().is_none(), "unexpected arguments");
        let cards = burn_fast_minicpm::vulkan::adapters()?;
        for (index, reason) in cards.skipped {
            eprintln!("Skipped {index}: {reason}");
        }
        ensure!(!cards.adapters.is_empty(), "no eligible hardware Vulkan GPU");
        for a in cards.adapters {
            println!(
                "{} {} {} {:?} free={} reserve={} subgroup={:?} fp64={} dedicated_transfer={} {}",
                a.index,
                a.uuid,
                a.name,
                a.profile,
                a.free_bytes,
                a.opening_reserve_bytes,
                a.subgroup_size,
                a.shader_fp64,
                a.dedicated_transfer,
                a.portable_reason.as_deref().unwrap_or_default()
            );
        }
        return Ok(());
    }
    let mode = args
        .next()
        .context("specify inspect, tokens, or chat")?
        .into_string()
        .map_err(|_| anyhow::anyhow!("invalid command"))?;
    let mut args = args.map(|v| v.to_string_lossy().into_owned()).peekable();
    // The original gpu-only CLI uses a per-type WGPU index and a 4096 MiB
    // default cap. Keep that contract even if the Vulkan loader orders GPUs
    // differently. Hardware discovery is explicitly requested with chat auto.
    #[cfg(any(feature = "gpu", feature = "polaris"))]
    let automatic = mode == "chat" && args.peek().is_some_and(|arg| arg == "auto");
    match mode.as_str() {
        "inspect" | "tokens" => {
            ensure!(args.next().is_none(), "unexpected arguments");
            let checkpoint = Checkpoint::open(path)?;
            if mode == "inspect" {
                println!("{:#?}", checkpoint.details());
                return Ok(());
            }
            let tok = checkpoint.tokenizer();
            let mut history = Vec::new();
            let mut old = Vec::<u32>::new();
            for row in std::io::stdin().lines() {
                let row = row?;
                let (q, a) = row.split_once('\t').context("provide question and reference reply separated by a tab")?;
                let ids = tok.prompt(&history, q)?;
                let prefix = ids.iter().zip(&old).take_while(|(a, b)| a == b).count();
                let answer = tok.encode(a)?;
                ensure!(tok.decode(&answer)? == a, "answer round trip failed");
                println!("prefix={prefix} prefill={} answer={}", ids.len() - prefix, answer.len());
                old = ids;
                old.extend(answer);
                history.push((q.into(), a.into()));
            }
        }
        #[cfg(any(feature = "polaris", feature = "gpu"))]
        "chat" if automatic || cfg!(feature = "polaris") => {
            use burn_fast_minicpm::vulkan::Session;
            use std::io::Write;
            let target = args.next().context("expected auto or an explicit device index and UUID")?;
            let pin = if target == "auto" {
                None
            } else {
                Some((
                    target.parse::<usize>().context("expected auto or Vulkan index")?,
                    args.next().context("expected UUID")?,
                ))
            };
            let cap = args
                .next()
                .map(|s| s.parse::<usize>())
                .transpose()?
                .map(|n| n.checked_mul(1 << 20).context("cache cap overflow"))
                .transpose()?;
            ensure!(automatic || cap.is_some(), "expected cache limit in MiB for a pinned native session");
            let cap = cap.unwrap_or(usize::MAX);
            ensure!(args.next().is_none(), "unexpected arguments");
            let pack = Checkpoint::open(path)?;
            let mut session = match pin {
                Some((index, uuid)) => Session::pinned(pack, index, &uuid, cap)?,
                None => Session::auto(pack, cap)?,
            };
            eprintln!("BURN_READY {}", session.snapshot());
            for line in std::io::stdin().lines() {
                let line = line?;
                match line.trim() {
                    "/exit" => break,
                    "/clear" => session.clear(),
                    "" => continue,
                    text => {
                        let reply = session.reply(text)?;
                        println!("{reply}");
                        std::io::stdout().flush()?;
                        eprintln!("BURN_TURN {}", session.snapshot());
                    }
                }
            }
            session.finish()?;
        }
        #[cfg(feature = "gpu")]
        "wgpu-chat" | "chat" => {
            use burn_fast_minicpm::{Device, Model, Options};
            use std::io::Write;
            let index = args.next().context("expected discrete GPU index")?.parse()?;
            let uuid = args.next().context("expected Vulkan device UUID")?;
            let mut opts = Options::default();
            if let Some(cap) = args.next() {
                opts.cache_limit_bytes = cap.parse::<u64>()?.checked_mul(1 << 20).context("cache cap overflow")?;
            }
            ensure!(args.next().is_none(), "unexpected arguments");
            let checkpoint = Checkpoint::open(path)?;
            let gpu = Device::open(index, &uuid)?;
            eprintln!("Burn WGPU on {} ({uuid})", gpu.name);
            let mut model = Model::load(gpu, checkpoint, opts)?;
            eprintln!("BURN_READY {:?}", model.stats());
            let mut history = vec![];
            for line in std::io::stdin().lines() {
                let q = line?;
                match q.trim() {
                    "/exit" => break,
                    "/clear" => {
                        model.clear();
                        history.clear();
                        continue;
                    }
                    "" => continue,
                    _ => {}
                }
                let ids = model.tokenizer().prompt(&history, &q)?;
                let reply = model.generate(&ids, 128)?;
                let answer = model.tokenizer().decode(&reply)?;
                println!("{answer}");
                std::io::stdout().flush()?;
                history.push((q, answer));
                eprintln!("BURN_TURN {:?}", model.stats());
            }
            model.finish()?;
        }
        _ => bail!("expected inspect, tokens or chat (chat requires the gpu or polaris feature)"),
    }
    Ok(())
}
