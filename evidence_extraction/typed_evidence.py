"""Typed evidence and deterministic grounding checks for CEMS regression."""
from dataclasses import dataclass
import json
import unicodedata

from scorer_reference import DIMENSIONS
from score_aes import messages, rpc, schema


@dataclass(frozen=True)
class CueSpec:
    labels: tuple[str, ...]
    guidance: str


SPECS = {
    "figurativeness": CueSpec(
        ("literal", "figurative", "mixed"),
        "literal：同一语境下按字面读得通，并简述所指。figurative：指出两个不同原文片段，"
        "分别填 span（本体）和 second_span（喻体或非字面谓词），support 说明具体共享属性或跨域关系。"
        "mixed：指出可解释的两种读法，仍需两个片段。单凭「是」或「像」不能判定比喻。",
    ),
    "meaningfulness": CueSpec(
        ("coherent", "ambiguous", "incoherent"),
        "选取支撑判断的词组，support 提供一句具体的整体释义、两种读法的歧义，或无法整合的具体语义冲突。",
    ),
    "valence": CueSpec(
        ("positive", "negative", "neutral", "mixed"),
        "定位情感线索，说明它对整句情感的作用，注意否定或修饰。neutral 可指出中性的陈述对象。",
    ),
    "difficulty_raw": CueSpec(
        ("direct_reading", "lexical_load", "inference_load", "ambiguity"),
        "给出具体的阅读线索，例如直接释义、少见词、需要跨域推理或歧义。不要预测量尺方向，不要给分。",
    ),
    "imageability": CueSpec(
        ("sensory_detail", "abstract_cue", "mixed"),
        "指出具体可想象的对象或感官属性。仅有抽象概念时指出概念，说明具体画面缺在哪里。",
    ),
    "naturalness": CueSpec(
        ("conventional_construction", "marked_collocation", "structural_conflict"),
        "用原文片段说明句式搭配、结构通顺性或具体冲突。不要把陌生或比喻直接当成不自然。",
    ),
}


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def validate(text, trait, raw):
    """Return a scoring-safe evidence card, or None with an audit reason."""
    label = raw["label"]
    first = raw["span"].strip()
    second = raw.get("second_span", "").strip()
    support = raw["support"].strip()
    if label == "abstain":
        return None, "model_abstained"
    if label not in SPECS[trait].labels:
        return None, "unsupported_label"
    if not first or first not in text or (second and second not in text):
        return None, "span_not_grounded"
    if len(normalize(text)) > 12 and normalize(first) == normalize(text):
        return None, "whole_text_quote"
    if second and normalize(first) == normalize(second):
        return None, "duplicate_spans"
    if trait == "figurativeness" and label in ("figurative", "mixed") and not second:
        return None, "missing_mapping_span"
    note, rubric = normalize(support), normalize(DIMENSIONS[trait]["zh"])
    sentence = normalize(text)
    if len(note) < 4:
        return None, "support_missing"
    if (note in (normalize(first), normalize(second), sentence)
            or note.startswith(("该表达是否", "这个表达是否", "是否"))
            or (len(note) >= 8 and (note in rubric or rubric in note))):
        return None, "support_repeats_rubric_or_input"
    if note in {
        "属于非字面比喻用法", "属于比喻用法", "没有明显的比喻或形象化用法",
        "表达清晰意义明确", "表达符合汉语常见使用习惯", "抽象概念缺乏具体细节",
    }:
        return None, "generic_support"
    value = {"kind": label, "quote": first, "finding": support}
    if second:
        value["related_quote"] = second
    return value, "grounded"


def extract_typed(url, model, text, dimension):
    if dimension == "familiarity":
        return None, "population_exposure_unobserved"
    spec = SPECS[dimension]
    labels = {
        "figurativeness": "literal=按字面可读，figurative=存在非字面谓词或跨域联系，mixed=存在两种具体读法",
        "meaningfulness": "coherent=可以给出具体的连贯释义，ambiguous=存在歧义，incoherent=可指出具体的语义冲突",
        "valence": "positive=偏正面，negative=偏负面，neutral=偏中性，mixed=同时有正负线索",
        "difficulty_raw": "direct_reading=可直接释义，lexical_load=词汇理解负担，inference_load=需要语境或映射，ambiguity=歧义",
        "imageability": "sensory_detail=存在可想象的具体特征，abstract_cue=特征主要是抽象概念，mixed=抽象与具体兼有",
        "naturalness": "conventional_construction=句式常规，marked_collocation=词语搭配有标记，structural_conflict=可指出语法冲突",
    }
    fields = schema({
        "label": {"type": "string", "enum": list(spec.labels)},
        "span": {"type": "string", "minLength": 1, "maxLength": 14},
        "support": {"type": "string", "minLength": 4, "maxLength": 38},
    })
    if dimension == "figurativeness":
        props = fields["properties"]
        fields = {"anyOf": [
            schema(dict(props, label={"type": "string", "enum": ["literal"]})),
            schema(dict(props, label={"type": "string", "enum": ["figurative", "mixed"]},
                        second_span={"type": "string", "minLength": 1, "maxLength": 14})),
        ]}
    prompt = messages(
        "给当前维度提出一条候选证据，返回紧凑 JSON。不要给分或复述量规。"
        "先找支撑判断的原文短片段，再说明这个片段支持什么。短语本身很短时可引用完整短语，"
        "仍需说明具体线索。只能从给定标签中选一个。",
        {"text": text, "dimension": dimension, "labels": labels[dimension], "label_use": spec.guidance},
    )
    response = rpc(url, "chat/completions", {
        "model": model, "messages": prompt, "max_tokens": 256, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": {"json": fields, "disable_any_whitespace": True},
    })
    choice = response["choices"][0]
    try:
        raw = json.loads(choice["message"]["content"] or "")
    except json.JSONDecodeError:
        if choice["finish_reason"] == "length":
            return None, "generation_truncated"
        raise
    return validate(text, dimension, raw)
