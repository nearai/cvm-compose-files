"""Run in the installed image after the patches are applied."""

import argparse
import functools
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--child", choices=("entry", "library"))
parser.add_argument("--results", type=Path)
args, remaining = parser.parse_known_args()

# Pydantic 2.11.10 and 2.14.3 give the same schema for this model; STRICT_ORDER is the
# openai 3.51.0 strict helper on it.
ORDER = json.loads(r"""{
 "$defs": {
  "Item": {
   "properties": {
    "sku": {
     "pattern": "^[A-Z]{3}-\\d{4}$",
     "title": "Sku",
     "type": "string"
    },
    "qty": {
     "maximum": 1000,
     "minimum": 1,
     "title": "Qty",
     "type": "integer"
    },
    "price": {
     "title": "Price",
     "type": "number"
    }
   },
   "required": [
    "sku",
    "qty",
    "price"
   ],
   "title": "Item",
   "type": "object"
  },
  "Status": {
   "enum": [
    "open",
    "closed"
   ],
   "title": "Status",
   "type": "string"
  }
 },
 "properties": {
  "id": {
   "format": "uuid",
   "title": "Id",
   "type": "string"
  },
  "status": {
   "$ref": "#/$defs/Status"
  },
  "kind": {
   "const": "order",
   "title": "Kind",
   "type": "string"
  },
  "created": {
   "format": "date-time",
   "title": "Created",
   "type": "string"
  },
  "due": {
   "format": "date",
   "title": "Due",
   "type": "string"
  },
  "window": {
   "format": "duration",
   "title": "Window",
   "type": "string"
  },
  "note": {
   "anyOf": [
    {
     "maxLength": 200,
     "type": "string"
    },
    {
     "type": "null"
    }
   ],
   "default": null,
   "title": "Note"
  },
  "url": {
   "format": "uri",
   "maxLength": 2083,
   "minLength": 1,
   "title": "Url",
   "type": "string"
  },
  "link": {
   "format": "uri",
   "minLength": 1,
   "title": "Link",
   "type": "string"
  },
  "ip": {
   "format": "ipv4",
   "title": "Ip",
   "type": "string"
  },
  "code": {
   "pattern": "^\\w+(\\.\\w+)*$",
   "title": "Code",
   "type": "string"
  },
  "phone": {
   "pattern": "^\\+?[0-9 ()\\-]{7,20}$",
   "title": "Phone",
   "type": "string"
  },
  "items": {
   "items": {
    "$ref": "#/$defs/Item"
   },
   "title": "Items",
   "type": "array"
  },
  "meta": {
   "additionalProperties": {
    "type": "integer"
   },
   "title": "Meta",
   "type": "object"
  }
 },
 "required": [
  "id",
  "status",
  "kind",
  "created",
  "due",
  "window",
  "url",
  "link",
  "ip",
  "code",
  "phone",
  "items",
  "meta"
 ],
 "title": "Order",
 "type": "object"
}""")
STRICT_ORDER = json.loads(r"""{
 "$defs": {
  "Item": {
   "properties": {
    "sku": {
     "pattern": "^[A-Z]{3}-\\d{4}$",
     "title": "Sku",
     "type": "string"
    },
    "qty": {
     "maximum": 1000,
     "minimum": 1,
     "title": "Qty",
     "type": "integer"
    },
    "price": {
     "title": "Price",
     "type": "number"
    }
   },
   "required": [
    "sku",
    "qty",
    "price"
   ],
   "title": "Item",
   "type": "object",
   "additionalProperties": false
  },
  "Status": {
   "enum": [
    "open",
    "closed"
   ],
   "title": "Status",
   "type": "string"
  }
 },
 "properties": {
  "id": {
   "format": "uuid",
   "title": "Id",
   "type": "string"
  },
  "status": {
   "$ref": "#/$defs/Status"
  },
  "kind": {
   "const": "order",
   "title": "Kind",
   "type": "string"
  },
  "created": {
   "format": "date-time",
   "title": "Created",
   "type": "string"
  },
  "due": {
   "format": "date",
   "title": "Due",
   "type": "string"
  },
  "window": {
   "format": "duration",
   "title": "Window",
   "type": "string"
  },
  "note": {
   "anyOf": [
    {
     "maxLength": 200,
     "type": "string"
    },
    {
     "type": "null"
    }
   ],
   "title": "Note"
  },
  "url": {
   "format": "uri",
   "maxLength": 2083,
   "minLength": 1,
   "title": "Url",
   "type": "string"
  },
  "link": {
   "format": "uri",
   "minLength": 1,
   "title": "Link",
   "type": "string"
  },
  "ip": {
   "format": "ipv4",
   "title": "Ip",
   "type": "string"
  },
  "code": {
   "pattern": "^\\w+(\\.\\w+)*$",
   "title": "Code",
   "type": "string"
  },
  "phone": {
   "pattern": "^\\+?[0-9 ()\\-]{7,20}$",
   "title": "Phone",
   "type": "string"
  },
  "items": {
   "items": {
    "$ref": "#/$defs/Item"
   },
   "title": "Items",
   "type": "array"
  },
  "meta": {
   "additionalProperties": {
    "type": "integer"
   },
   "title": "Meta",
   "type": "object"
  }
 },
 "required": [
  "id",
  "status",
  "kind",
  "created",
  "due",
  "window",
  "note",
  "url",
  "link",
  "ip",
  "code",
  "phone",
  "items",
  "meta"
 ],
 "title": "Order",
 "type": "object",
 "additionalProperties": false
}""")
# zod-to-json-schema 3.24.6 with default options on zod 3.25.76, without "$schema".
# ZOD3 leaves out its emoji field, whose \p{...} classes xgrammar does not compile.
ZOD3 = json.loads(r"""{
 "type": "object",
 "properties": {
  "email": {
   "type": "string",
   "format": "email"
  },
  "url": {
   "type": "string",
   "format": "uri"
  },
  "uuid": {
   "type": "string",
   "format": "uuid"
  },
  "cuid": {
   "type": "string",
   "pattern": "^[cC][^\\s-]{8,}$"
  },
  "cuid2": {
   "type": "string",
   "pattern": "^[0-9a-z]+$"
  },
  "ulid": {
   "type": "string",
   "pattern": "^[0-9A-HJKMNP-TV-Z]{26}$"
  },
  "datetime": {
   "type": "string",
   "format": "date-time"
  },
  "date": {
   "type": "string",
   "format": "date"
  },
  "time": {
   "type": "string",
   "format": "time"
  },
  "duration": {
   "type": "string",
   "format": "duration"
  },
  "ip": {
   "type": "string",
   "anyOf": [
    {
     "format": "ipv4"
    },
    {
     "format": "ipv6"
    }
   ]
  },
  "base64": {
   "type": "string",
   "contentEncoding": "base64"
  },
  "nanoid": {
   "type": "string",
   "pattern": "^[a-zA-Z0-9_-]{21}$"
  },
  "starts": {
   "type": "string",
   "pattern": "^ab"
  },
  "ends": {
   "type": "string",
   "pattern": "yz$"
  },
  "includes": {
   "type": "string",
   "pattern": "mm"
  },
  "status": {
   "type": "string",
   "enum": [
    "open",
    "closed"
   ]
  },
  "note": {
   "type": "string",
   "maxLength": 200
  },
  "tags": {
   "type": "array",
   "items": {
    "type": "string"
   },
   "maxItems": 5
  },
  "items": {
   "type": "array",
   "items": {
    "type": "object",
    "properties": {
     "sku": {
      "type": "string",
      "pattern": "^[A-Z]{3}-\\d{4}$"
     },
     "qty": {
      "type": "integer",
      "minimum": 1
     },
     "price": {
      "type": "number",
      "minimum": 0
     }
    },
    "required": [
     "sku",
     "qty",
     "price"
    ],
    "additionalProperties": false
   }
  },
  "meta": {
   "type": "object",
   "additionalProperties": {
    "type": "number"
   }
  },
  "kind": {
   "type": "string",
   "const": "order"
  }
 },
 "required": [
  "email",
  "url",
  "uuid",
  "cuid",
  "cuid2",
  "ulid",
  "datetime",
  "date",
  "time",
  "duration",
  "ip",
  "base64",
  "nanoid",
  "starts",
  "ends",
  "includes",
  "status",
  "tags",
  "items",
  "meta",
  "kind"
 ],
 "additionalProperties": false
}""")
EMOJI = {"type": "string", "pattern": r"^(\p{Extended_Pictographic}|\p{Emoji_Component})+$"}
ZOD3_FULL = dict(
    ZOD3, properties=dict(ZOD3["properties"], emoji=EMOJI), required=[*ZOD3["required"], "emoji"]
)
# Patterns of Pydantic 2.12.5 Decimal fields and of zod 4.6.7 duration, hostname, emoji.
GENERATED_PATTERNS = json.loads(r"""{
 "decimal": "^(?!^[-+.]*$)[+-]?0*\\d*\\.?\\d*$",
 "condecimal": "^(?!^[-+.]*$)[+-]?0*(?:\\d{0,8}|(?=[\\d.]{1,11}0*$)\\d{0,8}\\.\\d{0,2}0*$)",
 "duration": "^P(?:(\\d+W)|(?!.*W)(?=\\d|T\\d)(\\d+Y)?(\\d+M)?(\\d+D)?(T(?=\\d)(\\d+H)?(\\d+M)?(\\d+([.,]\\d+)?S)?)?)$",
 "hostname": "^(?=.{1,253}\\.?$)[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\\.[a-zA-Z0-9](?:[-0-9a-zA-Z]{0,61}[0-9a-zA-Z])?)*\\.?$",
 "emoji": "^(?=[\\s\\S]*[\\p{Extended_Pictographic}\\p{Regional_Indicator}\\u20E3])[\\p{Extended_Pictographic}\\p{Emoji_Component}]+$"
}""")

TOOL_PARSERS = {"deepseek_v41": "deepseek_v41", "glm47": "glm45"}
TOOL_CHOICES = ("auto", "required", "named")
NAMED = {"type": "function", "function": {"name": "f"}}
PLAIN_TOOL = {"type": "object", "properties": {"a": {"type": "string"}}}
# Older generators keep shared schemas under "definitions".
DEFINITIONS = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {"$ref": "#/definitions/Item"}}},
    "required": ["items"],
    "definitions": {
        "Item": {
            "type": "object",
            "properties": {"sku": {"type": "string", "pattern": "^[A-Z]{3}-\\d{4}{m}$"}},
            "required": ["sku"],
        }
    },
}
BOUNDED = {
    "type": "object",
    "properties": {"a": {"$ref": "#/$defs/{m}"}},
    "required": ["a"],
    "$defs": {"{m}": {"type": "string", "maxLength": 5}},
}
BOUNDED_PROPERTY = {
    "type": "object",
    "properties": {"{m}": {"type": "string", "maxLength": 5}},
    "required": ["{m}"],
}
DISPATCH = (
    'start: tool* {m}\n{m}[max_chars=10]: TEXT\nhead[lazy]: TEXT "<tool_call>"\n'
    'tool: head %json {"type": "object"} "</tool_call>"\nTEXT: /(\\n|.)*/\n'
)
SQL = (
    'root ::= select\nselect ::= "SELECT " column " from " table " where " condition\n'
    'column ::= "{m} " | "col_2 "\ntable ::= "table_1 " | "table_2 "\n'
    'condition ::= column "= " number\nnumber ::= "1 " | "2 "\n'
)


def generated(name, pattern):
    return {"type": "object", "properties": {name: {"type": "string", "pattern": pattern}}}


# (case, form, value); "{m}" in a value becomes the case's marker.
CASES = [
    ("json-caret-inside", "json", {"type": "string", "pattern": "a{m}^b"}),
    ("json-dollar-inside", "json", {"type": "string", "pattern": "a$b{m}"}),
    ("json-lookahead", "json", {"type": "string", "pattern": "(?={m})[a-z]+"}),
    ("json-negative-lookahead", "json", {"pattern": "^(?!{m})[a-z]+$"}),
    ("json-anchored-alternation", "json", {"pattern": "^{m}$|^b$"}),
    ("json-case-alternation", "json", {"pattern": "(?i)^{m}$|^b$"}),
    (
        "json-pattern-property",
        "json",
        {"type": "object", "patternProperties": {"^{m}$|^b$": {"type": "integer"}}},
    ),
    ("json-property-names", "json", {"propertyNames": {"pattern": "a^{m}"}}),
    ("json-pattern-key-in-data", "json", {"properties": {"c": {"const": {"pattern": "a^{m}"}}}}),
    ("json-ref-key-in-data", "json", {"type": "object", "default": {"$ref": "{m}.json"}}),
    (
        "json-nested",
        "json",
        {
            "type": "object",
            "properties": {"a": {"type": "array", "items": {"$ref": "#/$defs/s"}}},
            "$defs": {"s": {"type": "string", "pattern": "x^{m}"}},
        },
    ),
    ("json-ref-name", "json", {"properties": {"a": {"$ref": "#{m}"}}}),
    ("json-ref-file", "json", {"properties": {"a": {"$ref": "{m}.json#/$defs/a"}}}),
    ("json-ref-urn", "json", {"properties": {"a": {"$ref": "urn:{m}"}}}),
    ("json-text-repeated-key", "json-text", '{"pattern": "^b$", "pattern": "a^{m}"}'),
    ("pydantic-decimal", "json", generated("t", GENERATED_PATTERNS["decimal"])),
    ("pydantic-condecimal", "json", generated("t", GENERATED_PATTERNS["condecimal"])),
    ("zod4-duration", "json", generated("d", GENERATED_PATTERNS["duration"])),
    ("zod4-hostname", "json", generated("h", GENERATED_PATTERNS["hostname"])),
    ("zod4-emoji", "json", generated("e", GENERATED_PATTERNS["emoji"])),
    ("ebnf-caret-inside", "grammar", 'root ::= Regex("a{m}^b")'),
    ("ebnf-lookahead", "grammar", 'root ::= Regex("(?={m})[a-z]+")'),
    ("ebnf-escaped-caret", "grammar", 'root ::= Regex("a\\x5e{m}")'),
    ("ebnf-flags", "grammar", 'root ::= Regex("{m}$a", flags="i")'),
    (
        "ebnf-second-rule",
        "grammar",
        'root ::= "x" item\n# Regex("^")\nitem ::= Regex("[a-z]+") Regex("b{m}$c")',
    ),
    ("lark-case-insensitive", "grammar", "start: /a{m}^b/i"),
    ("lark-case-insensitive-lookahead", "grammar", "start: /(?!{m})[a-z]+/i"),
    ("lark-json-pattern", "grammar", 'start: %json {"pattern": "a$b{m}"}'),
    ("lark-json-ref", "grammar", 'start: %json {"properties": {"a": {"$ref": "#{m}"}}}'),
    ("lark-max-chars-rule-name", "grammar", DISPATCH),
    (
        "tag-json-schema",
        "tag",
        {"type": "structural_tag", "format": {"type": "json_schema", "json_schema": {"pattern": "a^{m}"}}},
    ),
    (
        "tag-nested",
        "tag",
        {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "x"},
                    {
                        "type": "tag",
                        "begin": "<a>",
                        "content": {
                            "type": "json_schema",
                            "json_schema": {"properties": {"q": {"pattern": "(?={m})q"}}},
                        },
                        "end": "</a>",
                    },
                ],
            },
        },
    ),
    (
        "tag-grammar",
        "tag",
        {"type": "structural_tag", "format": {"type": "grammar", "grammar": 'root ::= Regex("a{m}^b")'}},
    ),
    (
        "tag-ref",
        "tag",
        {
            "type": "structural_tag",
            "format": {"type": "json_schema", "json_schema": {"properties": {"a": {"$ref": "#{m}"}}}},
        },
    ),
    (
        "tag-structures",
        "tag",
        {
            "structures": [{"begin": "<a>", "schema": {"pattern": "a^{m}"}, "end": "</a>"}],
            "triggers": ["<a>"],
        },
    ),
    ("tool-caret-inside", "tool", {"type": "object", "properties": {"a": {"pattern": "a^{m}"}}}),
    ("tool-ref-name", "tool", {"type": "object", "properties": {"a": {"$ref": "#{m}"}}}),
    ("tool-output-json", "tool-output", {"response_format": {"pattern": "a^{m}"}}),
    ("tool-output-lark", "tool-output", {"grammar": "start: /a{m}^b/i"}),
    ("json-anchors-at-ends", "json", {"pattern": "^[A-Z]{2}-\\d{4}{m}$"}),
    ("json-escaped-anchors", "json", {"pattern": "^a\\^b\\$c[$^]{m}$"}),
    ("json-case-insensitive", "json", {"pattern": "(?i)^{m}[a-z]*$"}),
    ("json-group-alternation", "json", {"type": "string", "pattern": "^(?:{m}|b)$"}),
    ("json-ref-local", "json", {"properties": {"a": {"$ref": "#/$defs/s"}}, "$defs": {"s": {"title": "{m}"}}}),
    ("json-ref-root", "json", {"properties": {"a": {"type": "string"}, "b": {"$ref": "#"}}}),
    ("json-ref-definitions", "json", DEFINITIONS),
    ("json-object", "json-object", {}),
    ("pydantic-order", "json", ORDER),
    ("openai-strict-order", "json-strict", STRICT_ORDER),
    ("zod3-defaults", "json", ZOD3),
    ("zod3-defaults-full", "json-api", ZOD3_FULL),
    ("ebnf-supported", "grammar", 'root ::= Regex("^[a-z]+(?:-[a-z]+)*$") " " Regex("{m}\\\\$")'),
    ("ebnf-sql", "grammar", SQL),
    ("lark-case-insensitive-supported", "grammar", "start: /^{m}[a-z]+$/i"),
    ("lark-caret-inside-plain", "grammar", "start: /a{m}^b/"),
    ("lark-terminals", "grammar", 'start: NAME "={m}" NUMBER\nNAME: /[a-z_]+/\nNUMBER: /[0-9]+/\n'),
    ("regex-caret-inside", "regex", "a{m}^b"),
    ("regex-email", "regex", "{m}\\w+@\\w+\\.com\\n"),
    ("choice-anchors", "choice", ["{m}^", "b$"]),
    (
        "tag-regex",
        "tag",
        {"type": "structural_tag", "format": {"type": "regex", "pattern": "a{m}^b"}},
    ),
    (
        "tag-structures-order",
        "tag",
        {"structures": [{"begin": "<o>", "schema": STRICT_ORDER, "end": "</o>"}], "triggers": ["<o>"]},
    ),
    (
        "tag-bounded-definition",
        "tag",
        {
            "type": "structural_tag",
            "format": {"type": "json_schema", "json_schema": BOUNDED, "excludes": ["</x>"]},
        },
    ),
    (
        "tag-bounded-property",
        "tag",
        {
            "type": "structural_tag",
            "format": {"type": "json_schema", "json_schema": BOUNDED_PROPERTY, "excludes": ["</x>"]},
        },
    ),
    ("tool-pydantic-order", "tool", ORDER),
    ("tool-openai-strict-order", "tool", STRICT_ORDER),
    ("tool-bounded-definition", "tool", BOUNDED),
    ("tool-bounded-property", "tool", BOUNDED_PROPERTY),
    ("tool-nonstrict-order", "tool-nonstrict", ORDER),
    ("tool-nonstrict-lookahead", "tool-nonstrict", {"type": "object", "properties": {"a": {"pattern": "^(?!{m})[a-z]+$"}}}),
]


def marker(index):
    return "zqsynth" + "".join("abcdefghij"[int(d)] for d in f"{index:03d}")


def with_marker(value, index):
    if isinstance(value, str):
        return value.replace("{m}", marker(index))
    return json.loads(json.dumps(value).replace("{m}", marker(index)))


def needle(index):
    """The marker of a case, or the pattern of its one property."""
    case, form, value = CASES[index]
    if "{m}" in json.dumps(value):
        return marker(index)
    properties = value.get("properties", {}) if isinstance(value, dict) else {}
    if len(properties) == 1:
        return next(iter(properties.values())).get("pattern")
    return None


def is_lark(grammar):
    return "::=" not in grammar


def requests(form, value):
    """(variant, request body, tool parser) for each way the case reaches vLLM."""
    if form in ("json", "json-api", "json-strict"):
        schema = {"name": "o", "schema": value}
        if form == "json-strict":
            schema["strict"] = True
        return [("response_format", {"response_format": {"type": "json_schema", "json_schema": schema}}, None)]
    if form == "json-object":
        return [("response_format", {"response_format": {"type": "json_object"}}, None)]
    if form == "json-text":
        return [("structured_outputs", {"structured_outputs": {"json": value}}, None)]
    if form in ("grammar", "regex", "choice"):
        return [("structured_outputs", {"structured_outputs": {form: value}}, None)]
    if form == "tag":
        out = [("structured_outputs", {"structured_outputs": {"structural_tag": json.dumps(value)}}, None)]
        if "format" in value:
            out.append(("response_format", {"response_format": value}, None))
        return out
    if form in ("tool", "tool-nonstrict"):
        out = []
        for name in TOOL_PARSERS:
            for choice in TOOL_CHOICES:
                tool = {"name": "f", "description": "d", "parameters": value}
                if form == "tool":
                    tool["strict"] = True
                body = {
                    "tools": [{"type": "function", "function": tool}],
                    "tool_choice": NAMED if choice == "named" else choice,
                }
                out.append((f"{name}-{choice}", body, name))
        return out + ([("response-template", None, None)] if form == "tool" else [])
    tool = {"name": "f", "description": "d", "parameters": PLAIN_TOOL, "strict": True}
    body = {"tools": [{"type": "function", "function": tool}], "tool_choice": "auto"}
    if "response_format" in value:
        schema = {"name": "o", "schema": value["response_format"]}
        body["response_format"] = {"type": "json_schema", "json_schema": schema}
    else:
        body["structured_outputs"] = value
    return [(f"{name}-auto", body, name) for name in TOOL_PARSERS]


def engine_input(form, value):
    """What the engine compiles for a case the request path did not pass on."""
    if form in ("json-api", "tool-nonstrict"):
        return None, None
    if form == "json-object":
        return "JSON_OBJECT", ""
    if form in ("json", "json-strict", "tool"):
        return "JSON", json.dumps(value)
    if form == "json-text":
        return "JSON", value
    if form == "tool-output":
        if "response_format" in value:
            return "JSON", json.dumps(value["response_format"])
        return "GRAMMAR", value["grammar"]
    if form == "tag":
        return "STRUCTURAL_TAG", json.dumps(value)
    if form == "choice":
        return "CHOICE", json.dumps(value)
    return form.upper(), value


def make_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(ByteLevel.alphabet())
    tokenizer = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|endoftext|>"])
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<|endoftext|>")


class Refused(Exception):
    """A check returned False."""


def outcome(call, error_type):
    try:
        call()
    except error_type:
        return {"result": "rejected"}
    except Exception as error:
        return {"result": "error:" + type(error).__name__}
    return {"result": "ok"}


def entry_child():
    """Every case through the vLLM request path, then through the engine's grammar calls
    with what the request path produced (or the case itself, when it was rejected)."""
    import xgrammar as xgr
    from vllm.config import StructuredOutputsConfig
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.exceptions import VLLMValidationError
    from vllm.parser import response_template_grammar
    from vllm.parser.parser_manager import ParserManager
    from vllm.v1.structured_output.backend_types import StructuredOutputOptions
    from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend
    from vllm.v1.structured_output.request import get_structured_output_key

    tokenizer = make_tokenizer()
    vocab = len(tokenizer.get_vocab())
    model_config = types.SimpleNamespace(
        max_logprobs=20,
        get_vocab_size=lambda: vocab,
        is_diffusion=False,
        hf_config=types.SimpleNamespace(model_type="test"),
    )
    backend = XgrammarBackend(
        vllm_config=types.SimpleNamespace(
            structured_outputs_config=types.SimpleNamespace(disable_any_whitespace=False),
            model_config=model_config,
            speculative_config=None,
        ),
        tokenizer=tokenizer,
        vocab_size=vocab,
    )
    parsers = {
        name: ParserManager.get_parser(
            tool_parser_name=name,
            reasoning_parser_name=reasoning,
            enable_auto_tools=True,
            model_name="test",
        )
        for name, reasoning in TOOL_PARSERS.items()
    }
    bitmask = xgr.allocate_token_bitmask(1, vocab)

    def engine(option, spec, walk):
        """Compile, then take up to 8 offered tokens (the stop token when allowed, else the
        lowest id); each must pass validate_tokens and accept_tokens."""
        grammar = backend.compile_grammar(option, spec)
        while len(walk) < 8 and not grammar.is_terminated():
            grammar.fill_bitmask(bitmask, 0)
            words = bitmask[0].tolist()
            allowed = [i for i in range(vocab) if words[i // 32] >> (i % 32) & 1]
            token = tokenizer.eos_token_id if tokenizer.eos_token_id in allowed else allowed[0]
            if grammar.validate_tokens([token]) != [token] or not grammar.accept_tokens("r", [token]):
                raise AssertionError("offered token refused")
            walk.append(token)
        grammar.rollback(grammar.num_processed_tokens)
        grammar.reset()

    results = {}
    for index, (case, form, value) in enumerate(CASES):
        value = with_marker(value, index)
        for variant, body, parser_name in requests(form, value):
            produced = []

            def api(body=body, parser_name=parser_name, produced=produced):
                if body is None:
                    if not response_template_grammar._json_compiles(json.dumps(value)):
                        raise Refused
                    return
                request = ChatCompletionRequest(
                    model="test", messages=[{"role": "user", "content": "x"}], **body
                )
                if parser_name is not None:
                    request = parsers[parser_name](tokenizer).adjust_request(request)
                params = request.to_sampling_params(16, {})
                params.verify(model_config, None, StructuredOutputsConfig(), tokenizer)
                produced.append(params.structured_outputs)

            result = outcome(api, (VLLMValidationError, Refused))
            option = None
            if produced:
                structured = produced[0]
                result["backend"] = structured and structured._backend
                if result["backend"] == "xgrammar":
                    option, spec = get_structured_output_key(structured)
            else:
                kind, spec = engine_input(form, value)
                option = kind and StructuredOutputOptions[kind]
            if option is None:
                result["engine"] = {"result": "skipped"}
            else:
                walk = []
                result["engine"] = outcome(lambda: engine(option, spec, walk), VLLMValidationError)
                result["engine"]["walk"] = walk
            results[f"{case}/{variant}"] = result
    return results


def library_child():
    """Every case whose engine input is a JSON schema, grammar, regex or structural tag,
    straight into xgrammar's from_* and compile calls, as vLLM passes it on."""
    import xgrammar as xgr

    tokenizer = make_tokenizer()
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=len(tokenizer.get_vocab()))
    compiler = xgr.GrammarCompiler(info, cache_enabled=False)
    results = {}
    for index, (case, form, value) in enumerate(CASES):
        value = with_marker(value, index)
        kind, spec = engine_input(form, value)
        calls = []
        if kind == "JSON":
            calls = [xgr.Grammar.from_json_schema, compiler.compile_json_schema]
        elif kind == "GRAMMAR" and is_lark(spec):
            calls = [xgr.Grammar.from_lark, compiler.compile_lark]
        elif kind == "GRAMMAR":
            calls = [xgr.Grammar.from_ebnf, compiler.compile_grammar]
        elif kind == "REGEX":
            calls = [xgr.Grammar.from_regex, compiler.compile_regex]
        elif kind == "STRUCTURAL_TAG" and "structures" in value:
            items = [
                xgr.StructuralTagItem(begin=s["begin"], schema=json.dumps(s["schema"]), end=s["end"])
                for s in value["structures"]
            ]
            calls = [
                lambda _: xgr.Grammar.from_structural_tag(items, value["triggers"]),
                lambda _: compiler.compile_structural_tag(items, value["triggers"]),
            ]
        elif kind == "STRUCTURAL_TAG":
            calls = [xgr.Grammar.from_structural_tag, compiler.compile_structural_tag]
        results[case] = [outcome(lambda: call(spec), RuntimeError)["result"] for call in calls]
    return results


def run_child(kind):
    """Run one child with fd 1 and fd 2 on two files; return its exit code, results, the ids
    of cases whose needle is in either file and the lines on fd 2."""
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp, "results.json")
        stdout, stderr = Path(tmp, "stdout"), Path(tmp, "stderr")
        with open(stdout, "wb") as out, open(stderr, "wb") as err:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--child", kind, "--results", str(results)],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                cwd=tmp,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1"),
                timeout=1200,
            )
        data = json.loads(results.read_text()) if results.exists() else {}
        texts = stdout.read_bytes(), stderr.read_bytes()
    found = sorted(
        case
        for index, (case, *_) in enumerate(CASES)
        if needle(index) is not None and any(needle(index).encode() in text for text in texts)
    )
    return process.returncode, data, found, texts[1].splitlines()


# An xgrammar log line: "[HH:MM:SS] file:line: ", then the level name ("Warning: ", "Debug: ") if any.
XGRAMMAR_LINE = re.compile(rb"\[\d\d:\d\d:\d\d\] \S+:\d+: (?:(?:Warning|Debug): )?")


DEFAULT = ("ok", "xgrammar", "ok")
# Outcomes other than DEFAULT, by key: (request path, backend chosen, engine).
EXPECTED = {
    "zod4-emoji/response_format": ("rejected", None, "error:RuntimeError"),
    "pydantic-order/response_format": ("ok", "guidance", "skipped"),
    "openai-strict-order/response_format": ("ok", "guidance", "skipped"),
    "zod3-defaults-full/response_format": ("ok", "guidance", "skipped"),
    "tool-nonstrict-order/deepseek_v41-auto": ("ok", None, "skipped"),
    "tool-nonstrict-lookahead/deepseek_v41-auto": ("ok", None, "skipped"),
    **{f"{case}/response-template": ("ok", None, "ok") for case, form, _ in CASES if form == "tool"},
}


DIRECT_DEFAULT = ["ok", "ok"]
# Outcomes other than DIRECT_DEFAULT, by case: [from_* call, compile call]. json_object and choice
# have no from_* call here, and engine_input gives nothing for json-api and non-strict tools.
DIRECT_EXPECTED = {
    "json-object": [],
    "choice-anchors": [],
    "zod3-defaults-full": [],
    "tool-nonstrict-order": [],
    "tool-nonstrict-lookahead": [],
    "zod4-emoji": ["rejected", "rejected"],
}


@functools.cache
def children():
    return run_child("entry"), run_child("library")


class RequestPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entry, cls.library = children()

    def test_children_complete(self):
        self.assertEqual((self.entry[0], self.library[0]), (0, 0))
        self.assertEqual(len(self.library[1]), len(CASES))
        variants = sum(len(requests(form, value)) for _, form, value in CASES)
        self.assertEqual(len(self.entry[1]), variants)

    def test_markers_stay_out_of_process_output(self):
        self.assertEqual((self.entry[2], self.library[2]), ([], []))

    def test_requests_get_the_expected_outcome(self):
        failed = [
            key
            for key, r in self.entry[1].items()
            if (r["result"], r.get("backend"), r["engine"]["result"]) != EXPECTED.get(key, DEFAULT)
        ]
        self.assertEqual(failed, [])

    def test_direct_calls_get_the_expected_outcome(self):
        failed = [
            case
            for case, *_ in CASES
            if self.library[1][case] != DIRECT_EXPECTED.get(case, DIRECT_DEFAULT)
        ]
        self.assertEqual(failed, [])

    def test_stderr_holds_only_xgrammar_time_location_and_level(self):
        for *_, lines in (self.entry, self.library):
            self.assertTrue(lines)
            self.assertEqual(sum(not XGRAMMAR_LINE.fullmatch(line) for line in lines), 0)


if __name__ == "__main__":
    if args.child:
        # Python's own output goes to fd 1, so fd 2 holds only what native code writes.
        sys.stderr = sys.stdout
        kinds = {"entry": entry_child, "library": library_child}
        args.results.write_text(json.dumps(kinds[args.child]()))
    else:
        unittest.main(argv=[sys.argv[0], *remaining])
