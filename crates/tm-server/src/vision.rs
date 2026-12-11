//! Multimodal vision request parsing, Base64 image decoding (PNG / JPEG / WebP / BMP / PPM / GIF),
//! universal Jinja2 message normalization, and interleaved text/image prompt segmentation (`ADR-051`).

use base64::Engine as _;
use serde_json::{Value, json};
use tm_runtime::{RgbImage, VisionEmbeddings};
use tm_tokenizer::Tokenizer;

use crate::types::{ChatMessage, MessageContent};

/// Unique non-printable sentinel inserted for image parts in text-only fallback templates
/// and normalized OpenAI image parts (avoiding copying multi-megabyte Base64 blobs into MiniJinja).
pub const VISION_SENTINEL: &str = "\0__TM_VISION_EMBED__\0";

/// Candidate image placeholder markers emitted by VLM Jinja2 chat templates, checked in priority order.
const TEMPLATE_IMAGE_MARKERS: &[&str] = &[
    VISION_SENTINEL,
    "<|image_pad|>",
    "<|image|>",
    "<start_of_image>",
    "[IMG]",
    "<image>",
];

/// A contiguous text token span or projected visual embedding block in a multimodal prompt.
#[derive(Debug)]
pub enum PromptSegment {
    Tokens(Vec<u32>),
    Image(VisionEmbeddings),
}

/// Prepared prompt ready for prefill across CPU Paged KV, CPU `Session`, or CUDA `CudaRunner`.
#[derive(Debug)]
pub enum PreparedPrompt {
    TextOnly(Vec<u32>),
    Multimodal {
        segments: Vec<PromptSegment>,
        total_positions: usize,
        history_tokens: Vec<u32>,
    },
}

impl PreparedPrompt {
    pub fn total_positions(&self) -> usize {
        match self {
            PreparedPrompt::TextOnly(ids) => ids.len(),
            PreparedPrompt::Multimodal {
                total_positions, ..
            } => *total_positions,
        }
    }

    pub fn is_multimodal(&self) -> bool {
        matches!(self, PreparedPrompt::Multimodal { .. })
    }
}

/// Returns `true` if `part` represents an OpenAI / HuggingFace / Anthropic-bridge image item.
pub fn is_image_part(part: &Value) -> bool {
    let Some(obj) = part.as_object() else {
        return false;
    };
    if let Some(kind) = obj.get("type").and_then(Value::as_str)
        && matches!(kind, "image_url" | "input_image" | "image")
    {
        return true;
    }
    obj.contains_key("image_url") || obj.contains_key("image")
}

/// Returns `true` if any message in `messages` contains at least one multimodal image content part.
pub fn messages_have_images(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|msg| {
        matches!(
            &msg.content,
            Some(MessageContent::Parts(parts)) if parts.iter().any(is_image_part)
        )
    })
}

/// Extracts the raw URL / data-URI / base64 string from a recognized image content part.
pub fn extract_image_source(part: &Value) -> Result<&str, String> {
    let obj = part
        .as_object()
        .ok_or_else(|| "image content part must be a JSON object".to_string())?;

    if let Some(iu) = obj.get("image_url") {
        if let Some(s) = iu.as_str() {
            return Ok(s);
        }
        if let Some(s) = iu.get("url").and_then(Value::as_str) {
            return Ok(s);
        }
    }
    if let Some(s) = obj.get("image_data").and_then(Value::as_str) {
        return Ok(s);
    }
    if let Some(s) = obj.get("image").and_then(Value::as_str) {
        return Ok(s);
    }
    if let Some(s) = obj.get("url").and_then(Value::as_str) {
        return Ok(s);
    }
    if let Some(s) = obj.get("data").and_then(Value::as_str) {
        return Ok(s);
    }
    if let Some(s) = obj
        .get("source")
        .and_then(|src| src.get("data"))
        .and_then(Value::as_str)
    {
        return Ok(s);
    }

    Err(
        "image content part is missing 'image_url.url', 'image_url', 'image', or base64 'data'"
            .to_string(),
    )
}

/// Decodes a Base64 data URI (`data:image/<fmt>;base64,...`) or raw Base64 image payload
/// (`PNG`, `JPEG`, `WebP`, `BMP`, `PPM/PGM`, `GIF`) into an interleaved 8-bit [`RgbImage`].
pub fn decode_image_source(raw: &str) -> Result<RgbImage, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("image_url payload is empty".to_string());
    }
    if trimmed.len() >= 7
        && (trimmed[..7].eq_ignore_ascii_case("http://")
            || (trimmed.len() >= 8 && trimmed[..8].eq_ignore_ascii_case("https://")))
    {
        return Err(
            "remote http(s) image_url is not supported in local/offline mode; pass a base64 data URI (data:image/png;base64,...)"
                .to_string(),
        );
    }

    let b64_slice = if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data:") {
        let Some(comma_idx) = trimmed.find(',') else {
            return Err("malformed data URI image_url: missing ',' separator".to_string());
        };
        let meta = &trimmed[..comma_idx];
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err(
                "data URI image_url must be base64-encoded (expected 'data:image/<type>;base64,...')"
                    .to_string(),
            );
        }
        &trimmed[comma_idx + 1..]
    } else {
        trimmed
    };

    let cleaned: String;
    let payload: &[u8] = if b64_slice.bytes().any(|b| b.is_ascii_whitespace()) {
        cleaned = b64_slice
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        cleaned.as_bytes()
    } else {
        b64_slice.as_bytes()
    };

    if payload.is_empty() {
        return Err("base64 image payload is empty".to_string());
    }

    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(payload))
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(payload))
        .or_else(|_| base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(payload))
        .map_err(|e| format!("invalid base64 image payload: {e}"))?;

    let dyn_img = image::load_from_memory(&bytes)
        .map_err(|e| format!("failed to decode image bytes (PNG/JPEG/WebP/BMP/PNM/GIF): {e}"))?;
    let rgb = dyn_img.into_rgb8();
    let width = rgb.width() as usize;
    let height = rgb.height() as usize;
    if width == 0 || height == 0 {
        return Err("decoded image has zero width or height".to_string());
    }
    Ok(RgbImage {
        width,
        height,
        data: rgb.into_raw(),
    })
}

/// Returns `true` when `template_src` appears to inspect structured multimodal `content` parts
/// (as in Qwen2.5-VL / Qwen3.5 / Qwen4, Gemma 3/4, Pixtral, and SmolVLM Jinja2 templates).
pub fn template_supports_multimodal_parts(template_src: &str) -> bool {
    [
        "image_url",
        "'image'",
        "\"image\"",
        "<|image_pad|>",
        "<|vision_start|>",
        "<start_of_image>",
        "[IMG]",
        "<image>",
        "is iterable",
        "is sequence",
        "is not string",
    ]
    .iter()
    .any(|needle| template_src.contains(needle))
}

/// Extracts and decodes all image parts from `messages` in order and returns a lightweight
/// sanitized `Vec<ChatMessage>` suitable for Jinja2 rendering without cloning multi-megabyte
/// Base64 payloads into MiniJinja.
pub fn prepare_messages_and_extract_images(
    messages: &[ChatMessage],
    template_src: &str,
) -> Result<(Vec<ChatMessage>, Vec<RgbImage>), String> {
    let vision_aware = template_supports_multimodal_parts(template_src);
    let mut images: Vec<RgbImage> = Vec::new();
    let mut sanitized: Vec<ChatMessage> = Vec::with_capacity(messages.len());

    for msg in messages {
        let mut cloned = msg.clone();
        if let Some(MessageContent::Parts(ref parts)) = msg.content {
            if vision_aware {
                let mut norm_parts = Vec::with_capacity(parts.len());
                for part in parts {
                    if is_image_part(part) {
                        let raw = extract_image_source(part)?;
                        let img = decode_image_source(raw)?;
                        images.push(img);
                        norm_parts.push(json!({
                            "type": "image",
                            "image": VISION_SENTINEL,
                            "image_url": { "url": VISION_SENTINEL },
                        }));
                    } else {
                        norm_parts.push(part.clone());
                    }
                }
                cloned.content = Some(MessageContent::Parts(norm_parts));
            } else {
                let mut flattened = String::new();
                for part in parts {
                    if is_image_part(part) {
                        let raw = extract_image_source(part)?;
                        let img = decode_image_source(raw)?;
                        images.push(img);
                        flattened.push_str(VISION_SENTINEL);
                    } else if let Some(t) = part.get("text").and_then(Value::as_str) {
                        flattened.push_str(t);
                    }
                }
                cloned.content = Some(MessageContent::Text(flattened));
            }
        }
        sanitized.push(cloned);
    }

    Ok((sanitized, images))
}

/// Splits a rendered chat prompt around `K` image placeholders and tokenizes the surrounding
/// text spans into an interleaved [`PreparedPrompt::Multimodal`].
///
/// Only the first text span receives BOS (when `tok.add_bos` is true and the template has not
/// already emitted an explicit BOS string); subsequent spans after each image never inject extra BOS.
pub fn build_multimodal_prompt(
    rendered: &str,
    tok: &Tokenizer,
    encoded_images: Vec<VisionEmbeddings>,
) -> PreparedPrompt {
    let has_bos_already = !rendered.is_empty()
        && (rendered.starts_with("<|begin_of_text|>")
            || rendered.starts_with("<bos>")
            || rendered.starts_with("<s>"));
    let add_bos_first = tok.add_bos && !has_bos_already;

    if encoded_images.is_empty() {
        let clean = rendered.replace(VISION_SENTINEL, "");
        return PreparedPrompt::TextOnly(tok.encode(&clean, add_bos_first));
    }

    let k = encoded_images.len();
    let matched_marker = TEMPLATE_IMAGE_MARKERS
        .iter()
        .copied()
        .find(|&marker| rendered.matches(marker).count() == k);

    let mut segments: Vec<PromptSegment> = Vec::with_capacity(2 * k + 1);
    let mut history_tokens: Vec<u32> = Vec::new();
    let mut total_positions = 0usize;

    if let Some(marker) = matched_marker {
        let mut iter = encoded_images.into_iter();
        for (idx, raw_span) in rendered.split(marker).enumerate() {
            let span_owned;
            let span = if raw_span.contains(VISION_SENTINEL) {
                span_owned = raw_span.replace(VISION_SENTINEL, "");
                span_owned.as_str()
            } else {
                raw_span
            };
            let ids = tok.encode(span, idx == 0 && add_bos_first);
            if !ids.is_empty() {
                total_positions += ids.len();
                history_tokens.extend_from_slice(&ids);
                segments.push(PromptSegment::Tokens(ids));
            }
            if let Some(vis) = iter.next() {
                total_positions += vis.n_tokens;
                segments.push(PromptSegment::Image(vis));
            }
        }
    } else {
        // Fallback if a custom chat template omitted or duplicated image markers:
        // emit optional BOS, then all visual embedding blocks, then the tokenized text prompt.
        if add_bos_first && let Some(bos_id) = tok.bos_id {
            total_positions += 1;
            history_tokens.push(bos_id);
            segments.push(PromptSegment::Tokens(vec![bos_id]));
        }
        for vis in encoded_images {
            total_positions += vis.n_tokens;
            segments.push(PromptSegment::Image(vis));
        }
        let clean = rendered.replace(VISION_SENTINEL, "");
        let ids = tok.encode(&clean, false);
        if !ids.is_empty() {
            total_positions += ids.len();
            history_tokens.extend_from_slice(&ids);
            segments.push(PromptSegment::Tokens(ids));
        }
    }

    PreparedPrompt::Multimodal {
        segments,
        total_positions,
        history_tokens,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn make_test_png_base64(w: u32, h: u32) -> String {
        let mut img = image::RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                img.put_pixel(x, y, image::Rgb([(x * 37) as u8, (y * 53) as u8, 128]));
            }
        }
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Png)
            .expect("encode png");
        let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
        format!("data:image/png;base64,{b64}")
    }

    fn make_test_jpeg_base64(w: u32, h: u32) -> String {
        let mut img = image::RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                img.put_pixel(x, y, image::Rgb([200, 100, 50]));
            }
        }
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Jpeg)
            .expect("encode jpeg");
        let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
        format!("data:image/jpeg;base64,{b64}")
    }

    #[test]
    fn decodes_png_jpeg_and_rejects_remote_http_urls() {
        let png_uri = make_test_png_base64(8, 6);
        let decoded_png = decode_image_source(&png_uri).expect("decode png");
        assert_eq!(decoded_png.width, 8);
        assert_eq!(decoded_png.height, 6);
        assert_eq!(decoded_png.data.len(), 8 * 6 * 3);
        assert_eq!(decoded_png.data[2], 128);

        let jpg_uri = make_test_jpeg_base64(16, 12);
        let decoded_jpg = decode_image_source(&jpg_uri).expect("decode jpeg");
        assert_eq!(decoded_jpg.width, 16);
        assert_eq!(decoded_jpg.height, 12);
        assert_eq!(decoded_jpg.data.len(), 16 * 12 * 3);

        // Raw base64 (without data: prefix) and line-wrapped base64 also work.
        let raw_b64 = png_uri.split_once(',').expect("comma").1;
        let wrapped = format!("{}\n  {}\r\n", &raw_b64[..16], &raw_b64[16..]);
        let decoded_raw = decode_image_source(&wrapped).expect("decode raw wrapped base64");
        assert_eq!(decoded_raw.width, 8);
        assert_eq!(decoded_raw.height, 6);

        let err = decode_image_source("https://example.com/cat.png")
            .expect_err("remote URL must be rejected");
        assert!(err.contains("remote http(s)"));
    }

    #[test]
    fn normalizes_multimodal_parts_for_both_qwen_and_text_only_templates() {
        let png_uri = make_test_png_base64(4, 4);
        let msg = ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Parts(vec![
                json!({"type": "image_url", "image_url": {"url": png_uri}}),
                json!({"type": "text", "text": "describe this"}),
            ])),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: None,
        };
        assert!(messages_have_images(std::slice::from_ref(&msg)));

        let qwen_tmpl = "{%- for m in messages %}{%- for item in m.content %}{%- if 'image_url' in item %}<|vision_start|><|image_pad|><|vision_end|>{%- else %}{{ item.text }}{%- endif %}{%- endfor %}{%- endfor %}";
        let (sanitized_qwen, imgs_qwen) =
            prepare_messages_and_extract_images(std::slice::from_ref(&msg), qwen_tmpl)
                .expect("qwen sanitize");
        assert_eq!(imgs_qwen.len(), 1);
        assert!(matches!(
            sanitized_qwen[0].content,
            Some(MessageContent::Parts(_))
        ));

        let plain_tmpl = "{%- for m in messages %}{{ m.role + ': ' + m.content }}{%- endfor %}";
        let (sanitized_plain, imgs_plain) =
            prepare_messages_and_extract_images(std::slice::from_ref(&msg), plain_tmpl)
                .expect("plain sanitize");
        assert_eq!(imgs_plain.len(), 1);
        match &sanitized_plain[0].content {
            Some(MessageContent::Text(s)) => {
                assert_eq!(s, &format!("{VISION_SENTINEL}describe this"));
            }
            other => panic!("expected flattened Text for plain template, got {other:?}"),
        }
    }
}
