use mica_compiler::HostRequestFunction;
use mica_var::{Symbol, Value};
use mica_vm::{Builtin, BuiltinContext, RuntimeError};
use std::sync::Arc;

pub trait EmbeddingProvider: Send + Sync {
    fn embed_text(&self, model: &str, text: &str, kind: EmbeddingKind) -> Result<Vec<f64>, String>;
}

/// Whether a piece of text is being embedded as a search query or as a corpus
/// document. Asymmetric embedding models encode the two differently, so the
/// caller has to say which it means.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingKind {
    Query,
    Document,
}

impl EmbeddingKind {
    pub fn from_symbol(symbol: Symbol) -> Result<Self, String> {
        match symbol.name() {
            Some("query") => Ok(Self::Query),
            Some("document") => Ok(Self::Document),
            Some(other) => Err(format!(
                "embedding kind must be :query or :document, got :{other}"
            )),
            None => Err("embedding kind symbol is not interned".to_owned()),
        }
    }
}

/// Qwen3 embedding models expect queries to carry an instruction prefix and
/// documents to be embedded bare. Detecting the family by name is crude, but it
/// is all the OpenAI-compatible embedding wire format gives us.
pub fn is_qwen_embedding_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    if lower.starts_with("qwen") {
        return true;
    }
    if let Some(suffix) = lower.split('/').next_back() {
        return suffix.starts_with("qwen");
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingProviderKind {
    Deterministic,
    Disabled,
    Vllm,
}

#[derive(Default)]
pub struct DeterministicEmbeddingProvider;

impl EmbeddingProvider for DeterministicEmbeddingProvider {
    fn embed_text(
        &self,
        _model: &str,
        text: &str,
        _kind: EmbeddingKind,
    ) -> Result<Vec<f64>, String> {
        const DIMENSIONS: usize = 8;
        let mut buckets = [0.0f64; DIMENSIONS];
        for (index, ch) in text.chars().enumerate() {
            let slot = ((ch as usize).wrapping_add(index)) % DIMENSIONS;
            buckets[slot] += 1.0;
        }
        let norm = buckets
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let values = if norm == 0.0 {
            buckets.into_iter().collect::<Vec<_>>()
        } else {
            buckets
                .into_iter()
                .map(|value| value / norm)
                .collect::<Vec<_>>()
        };
        Ok(values)
    }
}

pub struct DisabledEmbeddingProvider;

impl EmbeddingProvider for DisabledEmbeddingProvider {
    fn embed_text(
        &self,
        model: &str,
        _text: &str,
        _kind: EmbeddingKind,
    ) -> Result<Vec<f64>, String> {
        Err(format!(
            "embedding provider is disabled; cannot embed with model {model:?}"
        ))
    }
}

pub struct RemoteEmbeddingProvider;

impl EmbeddingProvider for RemoteEmbeddingProvider {
    fn embed_text(
        &self,
        model: &str,
        text: &str,
        _kind: EmbeddingKind,
    ) -> Result<Vec<f64>, String> {
        Err(format!(
            "remote embedding provider requires host request execution; cannot synchronously embed text with model {model:?} and text length {}",
            text.len()
        ))
    }
}

pub fn embedding_provider(kind: EmbeddingProviderKind) -> Arc<dyn EmbeddingProvider> {
    match kind {
        EmbeddingProviderKind::Deterministic => Arc::new(DeterministicEmbeddingProvider),
        EmbeddingProviderKind::Disabled => Arc::new(DisabledEmbeddingProvider),
        EmbeddingProviderKind::Vllm => Arc::new(RemoteEmbeddingProvider),
    }
}

pub fn default_embedding_provider() -> Arc<dyn EmbeddingProvider> {
    embedding_provider(EmbeddingProviderKind::Deterministic)
}

pub fn host_request_functions(kind: EmbeddingProviderKind) -> Vec<(String, HostRequestFunction)> {
    match kind {
        EmbeddingProviderKind::Deterministic | EmbeddingProviderKind::Disabled => Vec::new(),
        EmbeddingProviderKind::Vllm => vec![(
            "embed_text".to_owned(),
            HostRequestFunction {
                service: Symbol::intern("embedding"),
                payload_fields: vec![
                    Symbol::intern("model"),
                    Symbol::intern("text"),
                    Symbol::intern("kind"),
                ],
                timeout: None,
            },
        )],
    }
}

pub struct EmbedTextBuiltin {
    provider: Arc<dyn EmbeddingProvider>,
}

impl EmbedTextBuiltin {
    pub fn new(provider: Arc<dyn EmbeddingProvider>) -> Self {
        Self { provider }
    }
}

impl Builtin for EmbedTextBuiltin {
    fn call(
        &self,
        _context: &mut BuiltinContext<'_, '_>,
        args: &[Value],
    ) -> Result<Value, RuntimeError> {
        if args.len() != 3 {
            return Err(RuntimeError::InvalidBuiltinCall {
                name: Symbol::intern("embed_text"),
                message: "expected embed_text(model, text, kind)".to_owned(),
            });
        }
        let Some(model) = args[0].with_str(str::to_owned) else {
            return Err(RuntimeError::InvalidBuiltinCall {
                name: Symbol::intern("embed_text"),
                message: "embedding model must be a string".to_owned(),
            });
        };
        let Some(text) = args[1].with_str(str::to_owned) else {
            return Err(RuntimeError::InvalidBuiltinCall {
                name: Symbol::intern("embed_text"),
                message: "embedding text must be a string".to_owned(),
            });
        };
        let Some(kind_symbol) = args[2].as_symbol() else {
            return Err(RuntimeError::InvalidBuiltinCall {
                name: Symbol::intern("embed_text"),
                message: "embedding kind must be :query or :document".to_owned(),
            });
        };
        let kind = EmbeddingKind::from_symbol(kind_symbol).map_err(|message| {
            RuntimeError::InvalidBuiltinCall {
                name: Symbol::intern("embed_text"),
                message,
            }
        })?;
        let values = self
            .provider
            .embed_text(&model, &text, kind)
            .map_err(|message| RuntimeError::InvalidBuiltinCall {
                name: Symbol::intern("embed_text"),
                message,
            })?;
        let mut out = Vec::with_capacity(values.len());
        for v in values {
            out.push(
                Value::float(v as f32).map_err(|_| RuntimeError::InvalidBuiltinCall {
                    name: Symbol::intern("embed_text"),
                    message: "embedding value is not a finite binary32 value".to_owned(),
                })?,
            );
        }
        Ok(Value::list(out))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        EmbeddingKind, EmbeddingProviderKind, host_request_functions, is_qwen_embedding_model,
    };
    use mica_var::Symbol;

    #[test]
    fn vllm_provider_registers_embed_text_host_request() {
        let functions = host_request_functions(EmbeddingProviderKind::Vllm);
        assert_eq!(functions.len(), 1);
        assert_eq!(functions[0].0, "embed_text");
        assert_eq!(functions[0].1.service.name(), Some("embedding"));
    }

    #[test]
    fn embed_text_host_request_carries_the_kind() {
        let functions = host_request_functions(EmbeddingProviderKind::Vllm);
        let fields = &functions[0].1.payload_fields;
        assert_eq!(
            fields
                .iter()
                .filter_map(|field| field.name())
                .collect::<Vec<_>>(),
            vec!["model", "text", "kind"]
        );
    }

    #[test]
    fn embedding_kind_parses_query_and_document() {
        assert_eq!(
            EmbeddingKind::from_symbol(Symbol::intern("query")),
            Ok(EmbeddingKind::Query)
        );
        assert_eq!(
            EmbeddingKind::from_symbol(Symbol::intern("document")),
            Ok(EmbeddingKind::Document)
        );
    }

    #[test]
    fn embedding_kind_rejects_other_symbols() {
        let error = EmbeddingKind::from_symbol(Symbol::intern("passage")).unwrap_err();
        assert!(error.contains(":passage"), "unhelpful message: {error}");
    }

    #[test]
    fn qwen_models_are_detected_bare_and_namespaced() {
        assert!(is_qwen_embedding_model("Qwen/Qwen3-Embedding-0.6B"));
        assert!(is_qwen_embedding_model("qwen3-embedding"));
        assert!(!is_qwen_embedding_model("text-embedding-3-small"));
        assert!(!is_qwen_embedding_model("openai/text-embedding-3-small"));
    }
}
