"""Offline pronunciation references and conservative spoken-number comparisons."""
import functools
import hashlib
from pathlib import Path
import re

CMU = Path(__import__("os").environ["VD_HOME"])/"cmudict.dict"
SHA = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"


@functools.lru_cache(maxsize=1)
def dictionary():
    # The synthesizer takes natural text. ARPAbet belongs only in the review notes.
    if not CMU.is_file():
        return {}
    data = CMU.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("CMUdict 校验不符，请核对词典版本")
    words = {}
    for line in data.decode("utf8").splitlines():
        word, _, phones = line.partition(' ')
        if word.isalpha():
            words[word] = phones.split('#',1)[0].strip()
    return words


def reference(word):
    if word.isascii() and word.isalpha() and len(word)>1:
        return dictionary().get(word.lower())


def normalized(text):
    if __package__:
        from .ming_tts import normalize_zh_text
    else:
        from ming_tts import normalize_zh_text
    return normalize_zh_text(text)


NUM = re.compile(r'(?:负|加)?(?:百分之)?[零一幺二三四五六七八九十百千万亿]+(?:点[零一幺二三四五六七八九十百千万亿]+)*')


def comparison_text(normalized_text):
    # Fold ASR variants only for comparison, never in the speech or transcript.
    return normalized_text.replace("幺", "一")


def _spoken_runs(text):
    # Avoid counting ordinary words next to an amount (e.g. 另一个套餐).
    return NUM.findall(re.sub(r"另一个|一共|一键|一起|一旦","",normalized(text)))


def numbers(text):
    return [comparison_text(run) for run in _spoken_runs(text)]


def number_target(text):
    if not re.search(r'[\d幺]', text):
        return []
    runs = _spoken_runs(text)
    if not runs:
        return []
    return [dict(key="数字读法",kind="numbers",listen=" / ".join(runs),
                 expected=[comparison_text(run) for run in runs])]


def number_check(target,heard):
    got = numbers(heard)
    # Digits printed by ASR do not prove the speaker used the intended reading.
    state = "unverified_digits" if re.search(r"\d",heard) else "listen"
    return dict(target,actual=got,finding=state if got==target["expected"] else "number_mismatch")
