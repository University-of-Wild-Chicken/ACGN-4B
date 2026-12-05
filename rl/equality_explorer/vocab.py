"""Fixed masked Alloy vocabulary. CompFilter terminals can span several surface lexemes."""
import re
import subprocess
from pathlib import Path

PAD, BOS, SEP, EOS = range(4)
# Names and spellings from edu.mit.csail.sdg.parser.CompSym in lib/alloy.jar.
# The quantifier/multiplicity ambiguity is resolved by Alloy when parsing.
_KEYWORDS = """abstract all and as assert after always before but check disj else enum
eventually exactly expect extends fact for fun historically iden iff implies in let
lone module no none not once one open or pred private releases run seq set sig since
some sum this triggered univ until var""".split()
_PUNCT = dict(AT="@", GT=">", ARROW="->", COMMA=",", RBRACE="}", RPAREN=")",
              LT="<", LBRACE="{", LPAREN="(", SHR=">>>", TILDE="~", SHL="<<",
              SHA=">>", SLASH="/", PLUS="+", DOMAIN="<:", STAR="*", DOT=".",
              AMPERSAND="&", LTE="<=", MINUS="-", GTE=">=", COLON=":",
              RBRACKET="]", CARET="^", PLUSPLUS="++", RANGE=":>", PRIME="'",
              BAR="|", LBRACKET="[", EQUALS="=", HASH="#", TRCSEQ=";")
TERMINALS = {word.upper(): word for word in _KEYWORDS}
TERMINALS.update(_PUNCT, TIME="steps", INT="int", SIGINT="Int", STRING="String",
                 ID="S0", NUMBER="0", STR='"x"', EOF="<eos>", TOTALORDER="pred / totalOrder")
for _word in ("add", "sub", "mul", "div", "rem", "min", "max", "next"):
    TERMINALS["INT" + _word.upper()] = "fun / " + _word
for _word in ("all", "no", "some", "one", "lone", "sum"):
    TERMINALS[_word.upper() + "2"] = _word
for _op in ("EQUALS", "IN", "LT", "LTE", "GT", "GTE"):
    TERMINALS["NOT" + _op] = "not " + TERMINALS[_op]
for _left in ("ANY", "SOME", "ONE", "LONE"):
    for _right in ("ANY", "SOME", "ONE", "LONE"):
        if _left != "ANY" or _right != "ANY":
            TERMINALS[f"{_left}_ARROW_{_right}"] = " ".join(
                p for p in (_left.lower() if _left != "ANY" else "", "->",
                            _right.lower() if _right != "ANY" else "") if p)

_ALIASES = """! && || => <=> =< :: disjoint ‘ ’""".split()
_SYMBOLS = sorted({t for v in TERMINALS.values() for t in v.split()
                   if t not in {"S0", '"x"', "<eos>"}} | set(_ALIASES) |
                  {str(i) for i in range(32)})
_NAMES = [f"{prefix}{i}" for prefix, count in (("S", 128), ("F", 128), ("V", 256))
          for i in range(count)]
# Strings and out-of-inventory numeric literals retain their exact UTF-8 payload.
_TOKENS = tuple(["<pad>", "<bos>", "<sep>", "<eos>"] + _SYMBOLS + _NAMES +
                ["<literal>", "</literal>"] + [f"<byte{i}>" for i in range(256)])
_IDS = {token: i for i, token in enumerate(_TOKENS)}
_BYTE = _IDS["<byte0>"]
_PUNCT_PATTERN = "|".join(re.escape(t) for t in sorted(
    (set(_PUNCT.values()) | set(_ALIASES)) - {"disjoint"}, key=lambda t: (-len(t), t)))
_LEX = re.compile(r'\s+|//[^\r\n]*|--[^\r\n]*|/\*[\s\S]*?\*/|"(?:[^"\\\r\n]|\\.)*"'
                  r'|[A-Za-z_$][A-Za-z_$0-9]*|0x[0-9a-fA-F_]+|0b[01_]+|[0-9][0-9_]*|'
                  + _PUNCT_PATTERN)


def tokens():
    return _TOKENS


def lex(text):
    """Yield surface tokens; reject gaps instead of silently losing input."""
    pos = 0
    while pos < len(text):
        match = _LEX.match(text, pos)
        if not match:
            raise ValueError(f"unexpected input at offset {pos}: {text[pos:pos+12]!r}")
        pos = match.end()
        value = match.group()
        if not value.isspace() and not value.startswith(("//", "--", "/*")):
            yield value


def encode(text):
    ids = []
    for token in lex(text):
        if token in _IDS:
            ids.append(_IDS[token])
        elif token.startswith('"') or token[0].isdigit():
            ids.extend([_IDS["<literal>"], *(_BYTE + b for b in token.encode()),
                        _IDS["</literal>"]])
        else:
            raise ValueError(f"unmasked identifier {token!r}")
    return ids


def decode(ids):
    out = []
    literal = None
    for i in ids:
        token = _TOKENS[i]
        if token == "<literal>" and literal is None:
            literal = bytearray()
        elif token == "</literal>" and literal is not None:
            value = literal.decode("utf-8", errors="replace")
            # A generated literal must be a single number/string token.
            try:
                is_literal = bool(value and (value[0].isdigit() or value[0] == '"')
                                  and list(lex(value)) == [value])
            except ValueError:
                is_literal = False
            out.append(value if is_literal else "<invalid-literal>")
            literal = None
        elif literal is not None and _BYTE <= i < _BYTE + 256:
            literal.append(i - _BYTE)
        elif literal is not None:
            return "<invalid-literal>"
        else:
            out.append(token)
    return " ".join(out) if literal is None else "<invalid-literal>"


def check_inventory(alloy_jar: Path):
    listing = subprocess.check_output(["javap", "-classpath", str(alloy_jar),
                                       "edu.mit.csail.sdg.parser.CompSym"], text=True)
    actual = set(re.findall(r"public static final int (\w+);", listing)) - {"error"}
    if actual != set(TERMINALS):
        raise ValueError(f"parser terminal mismatch: {actual ^ set(TERMINALS)}")
    for name, spelling in TERMINALS.items():
        if name != "EOF":
            encode(spelling)
    return len(actual)
