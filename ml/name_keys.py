"""Player-name join keys for the ML tools.

A copy of normalize_player_name (and the mojibake repair it relies on) from
smartscore/nhl_lineups.py, so ml/ imports nothing from the Lambda app. Keep the
two in step if the folding rules change.
"""

import re

from unidecode import unidecode

# A latin-1 mojibake marker is a UTF-8 lead byte rendered in U+00C0-U+00FF
# (e.g. the 'a-circumflex' of a mangled right single quote) immediately
# followed by a C1 control byte U+0080-U+00BF.
_MOJIBAKE_MARKER = re.compile("[\u00c0-\u00ff][\u0080-\u00bf]")


def _repair_mojibake(text: str) -> str:
    """Undo UTF-8 bytes that were decoded as latin-1 somewhere upstream.

    The NHL.com article body carries apostrophes as ``Oâ€™Reilly`` (the UTF-8
    bytes for ``’`` re-read as latin-1). Transliterating that directly yields
    ``OaReilly``, which can never match a real ``O'Reilly``. Recovering the
    original characters first is what makes the join work.
    """
    if not _MOJIBAKE_MARKER.search(text):
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        # Not actually latin-1 mojibake; leave the text untouched.
        return text


def normalize_player_name(name: str) -> str:
    """
    Reduce a player name to a join key.

    Downstream joins in this service match players by name, and sources disagree on
    hyphens, apostrophes, accents and character encoding (``Ukko-Pekka Luukkonen``
    vs ``Ukko Pekka Luukkonen``, ``Ryan O'Reilly`` vs ``Ryan O’Reilly`` vs the
    double-encoded ``Ryan Oâ€™Reilly``). Fold all of those away so a cosmetic
    difference cannot break a match.
    """
    folded = _repair_mojibake(name or "")
    folded = unidecode(folded).lower()
    folded = folded.replace("’", "'").replace("`", "'")
    return re.sub(r"[^a-z0-9]+", "", folded)
