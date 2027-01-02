use anyhow::{Context, Result, bail, ensure};
use burn_fast_minicpm::Checkpoint;
#[cfg(any(feature = "polaris", feature = "gpu"))]
const DEFAULT_DUAL_CAP: usize = 5120 << 20;
#[cfg(any(feature = "polaris", feature = "gpu"))]
fn cache_cap(s: Option<String>) -> Result<Option<usize>> {
    s.map(|v| v.parse::<usize>()?.checked_mul(1 << 20).context("cache cap overflow")).transpose()
}
fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().context("usage: burn-fast-minicpm devices | cuda-info INDEX | MODEL.bpk cuda-chat INDEX UUID [MAX_NEW_TOKENS] | MODEL.bpk inspect | preflight | tokens | chat auto [CACHE_MiB] | chat INDEX UUID CACHE_MiB | dual-plan [TOTAL_CACHE_MiB] | dual-chat auto [TOTAL_CACHE_MiB] [MAX_NEW_TOKENS] | dual-chat SECONDARY UUID MAIN UUID TOTAL_CACHE_MiB [MAX_NEW_TOKENS]")?;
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
                "{} {} {} {:?} process_budget={} free={} reserve={} subgroup={:?} fp64={} dedicated_transfer={} {}",
                a.index,
                a.uuid,
                a.name,
                a.profile,
                a.process_budget_bytes,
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
    #[cfg(feature = "cuda")]
    if path == "cuda-info" {
        let index = args.next().context("expected CUDA index")?.to_string_lossy().parse()?;
        ensure!(args.next().is_none(), "unexpected arguments");
        println!("{}", burn_fast_minicpm::cuda::device_info(index)?);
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
    #[cfg(not(feature = "polaris"))]
    ensure!(
        !matches!(mode.as_str(), "dual-chat" | "dual-plan"),
        "dual mode requires the native polaris or vulkan feature"
    );
    match mode.as_str() {
        #[cfg(feature = "polaris")]
        "dual-plan" => {
            let cap = cache_cap(args.next())?.unwrap_or(DEFAULT_DUAL_CAP);
            ensure!(args.next().is_none(), "unexpected arguments");
            let pair = burn_fast_minicpm::vulkan::dual_plan(Checkpoint::open_protected(path)?, cap)?;
            for (role, stage) in [("secondary", pair.secondary), ("main", pair.main)] {
                let a = stage.adapter;
                let display = stage.primary_display.map_or("unknown", |yes| if yes { "yes" } else { "no" });
                println!(
                    "BURN_DUAL_PLAN role={role} index={} uuid={} name={:?} primary_display={display} blocks={:?} weights={} mapped={} cache_ceiling={} process_budget={} free={} reserve={}",
                    a.index,
                    a.uuid,
                    a.name,
                    stage.blocks,
                    stage.weight_bytes,
                    stage.mapped_bytes,
                    stage.cache_ceiling_bytes,
                    a.process_budget_bytes,
                    a.free_bytes,
                    a.opening_reserve_bytes
                );
            }
        }
        #[cfg(feature = "cuda")]
        "cuda-chat" => {
            use burn_fast_minicpm::cuda::Session;
            use std::io::Write;
            let index = args.next().context("expected CUDA index")?.parse()?;
            let uuid = args.next().context("expected GPU UUID from cuda-info")?;
            let limit = args.next().map(|s| s.parse::<usize>()).transpose()?.unwrap_or(128);
            ensure!((1..=128).contains(&limit) && args.next().is_none(), "expected 1..=128 output tokens");
            let mut session = Session::load(Checkpoint::open_protected(path)?, index, &uuid)?;
            eprintln!("BURN_READY {}", session.snapshot());
            for line in std::io::stdin().lines() {
                let q = line?;
                match q.trim() {
                    "/exit" => break,
                    "/clear" => {
                        session.clear();
                        continue;
                    }
                    "" => continue,
                    _ => {}
                }
                println!("{}", session.reply(&q, limit)?);
                std::io::stdout().flush()?;
                eprintln!("BURN_TURN {}", session.snapshot());
            }
            session.finish()?;
        }
        #[cfg(any(feature = "gpu", feature = "polaris", feature = "cuda"))]
        "preflight" => {
            ensure!(args.next().is_none(), "unexpected arguments");
            let checkpoint = Checkpoint::open_protected(path)?;
            println!("BURN_HOST_OK weights={}", checkpoint.details().weight_bytes);
        }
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
        "chat" | "dual-chat" if automatic || cfg!(feature = "polaris") => {
            use burn_fast_minicpm::vulkan::Session;
            use std::io::Write;
            let target = args.next().context("expected auto or an explicit device index and UUID")?;
            let dual = mode == "dual-chat";
            let pin = if target == "auto" {
                None
            } else {
                Some((
                    target.parse::<usize>().context("expected auto or Vulkan index")?,
                    args.next().context("expected UUID")?,
                ))
            };
            #[cfg(feature = "polaris")]
            let second_pin = if dual && pin.is_some() {
                let index = args.next().context("expected main GPU index")?.parse::<usize>()?;
                let uuid = args.next().context("expected main GPU UUID")?;
                let (first, id) = pin.as_ref().context("missing secondary pin")?;
                burn_fast_minicpm::polaris::Session::validate_pair((*first, id), (index, &uuid))?;
                Some((index, uuid))
            } else {
                None
            };
            let cap = cache_cap(args.next())?;
            ensure!(pin.is_none() || cap.is_some(), "expected cache limit in MiB for a pinned native session");
            let cap = cap.unwrap_or(if dual { DEFAULT_DUAL_CAP } else { usize::MAX });
            let max_new = if dual { args.next().map(|s| s.parse::<usize>()).transpose()?.unwrap_or(128) } else { 128 };
            ensure!((1..=128).contains(&max_new), "output limit must be 1..=128");
            ensure!(args.next().is_none(), "unexpected arguments");
            let pack = Checkpoint::open_protected(path)?;
            let mut session = match pin {
                Some((index, uuid)) => {
                    #[cfg(feature = "polaris")]
                    if let Some((other, id)) = second_pin {
                        Session::dual(pack, (index, &uuid), (other, &id), cap)?
                    } else {
                        Session::pinned(pack, index, &uuid, cap)?
                    }
                    #[cfg(not(feature = "polaris"))]
                    Session::pinned(pack, index, &uuid, cap)?
                }
                #[cfg(feature = "polaris")]
                None if dual => Session::dual_auto(pack, cap)?,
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
                        let reply = session.reply_limited(text, max_new)?;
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
            let checkpoint = Checkpoint::open_protected(path)?;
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
