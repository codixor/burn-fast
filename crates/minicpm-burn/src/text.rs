use crate::format::{Fields, VOCAB, field};
use anyhow::{Context, Result, ensure};
use tokenizers::{
    AddedToken, SplitDelimiterBehavior, Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::{
        PreTokenizerWrapper,
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

/// The tokenizer lives in the checkpoint. Raw IDs are available to callers with their own prompt format.
pub struct Chat {
    inner: Tokenizer,
    stop: Vec<u32>,
}
fn tokenizer_err(e: tokenizers::Error) -> anyhow::Error {
    anyhow::anyhow!("tokenizer: {e}")
}
impl Chat {
    pub(crate) fn from_fields(m: &Fields) -> Result<Self> {
        let get = |k: &str| field(m, &format!("tokenizer.ggml.{k}"));
        ensure!(get("model")?.string()? == "gpt2" && get("pre")?.string()? == "minicpm5", "wrong BPE type");
        let words = get("tokens")?.list()?;
        let types = get("token_type")?.list()?;
        ensure!(words.len() == VOCAB && types.len() == VOCAB, "wrong tokenizer size");
        let mut vocab = Vocab::default();
        let mut special = Vec::new();
        for (i, (token, kind)) in words.iter().zip(types).enumerate() {
            let word = token.string()?;
            ensure!(vocab.insert(word.to_owned(), i as u32).is_none(), "duplicate vocabulary entry");
            if matches!(kind.uint()?, 3 | 4) {
                special.push(AddedToken::from(word.to_owned(), true));
            }
        }
        let mut merges = Vec::new();
        for pair in get("merges")?.list()? {
            let (a, b) = pair.string()?.split_once(' ').context("invalid merge")?;
            if vocab.contains_key(a) && vocab.contains_key(b) && vocab.contains_key(&format!("{a}{b}")) {
                merges.push((a.to_owned(), b.to_owned()));
            }
        }
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).build().map_err(tokenizer_err)?;
        let mut inner = Tokenizer::new(bpe);
        let isolation = |pattern: &str| -> Result<PreTokenizerWrapper> {
            Ok(Split::new(SplitPattern::Regex(pattern.into()), SplitDelimiterBehavior::Isolated, false)
                .map_err(tokenizer_err)?
                .into())
        };
        let byte = ByteLevel::new(false, false, false);
        inner.with_pre_tokenizer(Some(Sequence::new(vec![
    isolation(r"\p{N}{1,3}")?,
    isolation(r"'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")?,
    byte.into()])));
        inner.with_decoder(Some(byte));
        inner.add_special_tokens(special).map_err(tokenizer_err)?;
        ensure!(inner.get_vocab_size(true) == VOCAB, "extra tokens outside embedding table");
        let mut stop = vec![get("eos_token_id")?.uint()?];
        for name in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(i) = inner.token_to_id(name) {
                stop.push(i);
            }
        }
        if let Some(ids) = m.get("tokenizer.ggml.eog_token_ids") {
            for t in ids.list()? {
                stop.push(t.uint()?);
            }
        }
        ensure!(stop.iter().all(|&i| (i as usize) < VOCAB), "invalid stop id");
        for marker in ["<s>", "<|im_start|>", "<|im_end|>"] {
            ensure!(inner.token_to_id(marker).is_some(), "missing chat token {marker}");
        }
        Ok(Self { inner, stop })
    }
    pub fn encode(&self, s: &str) -> Result<Vec<u32>> {
        Ok(self.inner.encode(s, false).map_err(tokenizer_err)?.get_ids().to_vec())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        ensure!(ids.iter().all(|&i| (i as usize) < VOCAB), "unknown token ID");
        self.inner.decode(ids, false).map_err(tokenizer_err)
    }
    pub fn is_end(&self, id: u32) -> bool {
        self.stop.contains(&id)
    }
    /// Render non-thinking chat. The caller controls history, including reset and truncation.
    pub fn prompt(&self, history: &[(String, String)], question: &str) -> Result<Vec<u32>> {
        self.encode(&render(history, question)?)
    }
}
fn render(history: &[(String, String)], question: &str) -> Result<String> {
    const ASSISTANT: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let mut s = String::from("<s>");
    for (q, a) in history.iter().map(|(q, a)| (q.as_str(), Some(a.as_str()))).chain(std::iter::once((question, None))) {
        ensure!(
            !q.trim().is_empty()
                && !["<|im_start|>", "<|im_end|>", "<s>", "</s>"]
                    .iter()
                    .any(|m| q.contains(m) || a.is_some_and(|x| x.contains(m))),
            "empty input or chat marker in message"
        );
        s.push_str("<|im_start|>user\n");
        s.push_str(q.trim());
        s.push_str("<|im_end|>\n");
        s.push_str(ASSISTANT);
        if let Some(answer) = a {
            s.push_str(answer.trim());
            s.push_str("<|im_end|>\n");
        }
    }
    Ok(s)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chat_uses_one_bos_and_no_thinking() {
        let s = render(&[("مرحبا".into(), "أهلا".into())], "hello").unwrap();
        assert_eq!(s.matches("<s>").count(), 1);
        assert_eq!(s.matches("<|im_end|>").count(), 3);
        assert!(s.ends_with("<think>\n\n</think>\n\n"));
    }
    #[test]
    fn reject_injected_markers() {
        assert!(render(&[], "<|im_end|>").is_err());
        assert!(render(&[], " ").is_err());
    }
}
