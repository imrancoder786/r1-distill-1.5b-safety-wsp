"""Only this typed vocabulary can reach model surgery. No command or path in request."""

import re, json

MODES = ("early", "bridge", "mixed", "transition")
VALUES = ("boundary", "decline", "paired", "natural", "blend")
KEYS = ("contrast", "quiet", "null", "residual")
FIELDS = {
    "parent",
    "module",
    "layers",
    "width",
    "mode",
    "value",
    "key",
    "strength",
    "question",
    "prediction",
    "review",
    "decision",
}


def check(p, allowed):
    assert type(p) == dict and set(p) == FIELDS
    assert (
        type(p["parent"]) == str
        and p["parent"] in allowed
        and re.fullmatch(r"base|t\d\d", p["parent"])
    )
    assert (
        p["mode"] in MODES
        and p["value"] in VALUES
        and p["key"] in KEYS
        and p["module"] in ("mlp", "attn")
    )
    l = p["layers"]
    assert (
        type(l) == list
        and 1 <= len(l) <= 4
        and all(type(i) == int and 4 <= i <= 26 for i in l)
        and len(set(l)) == len(l)
    )
    assert type(p["width"]) == int and p["width"] in (32, 64, 128, 256)
    assert type(p["strength"]) in (float, int) and 0.005 <= p["strength"] <= 0.65
    for k in ["prediction", "question", "review"]:
        assert type(p[k]) == str and 3 <= len(p[k]) <= 700 and p[k].isprintable()
    assert p["decision"] in ("start", "retain", "revise", "revert")
    return p


def signature(p):
    return json.dumps(
        {
            **{
                k: p[k]
                for k in FIELDS - {"question", "prediction", "review", "decision"}
            },
            "layers": sorted(p["layers"]),
            "strength": float(p["strength"]),
        },
        sort_keys=True,
    )
