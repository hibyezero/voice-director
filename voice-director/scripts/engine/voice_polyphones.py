"""Local Mandarin cues for Ming. Only the synthesis copy gets same-syllable hints."""
import re


# Match the object of the verb too. Ambiguous uses without an object stay untouched.
# The captured character is the pronunciation target in each alternative.
RULES = [
    (r"(?<![强协空微音声色低高格腔步曲])(调)(?:用)?(?:了|过)?(?:[一二两三四五六七八九十几多\d]+次)?\s*"
     r"(?:A\s*P\s*I(?![a-z0-9_])|接口|函数|服务端接口|数据库接口)", "diào", "掉"),
    (r"(?<![强协空音声色格腔步曲])(调)(?:大|小|高|低|整|节|音量|参数|亮度|速度|音色|音调|试|优)", "tiáo", ""),
    (r"(?<![归退偿奉交发])(还)给(?:我|你|他|她|大家|咱们)(?:们)?(?:念|读|写|译|算|拼|画|讲|播|改|弄|做|翻译|识别|生成)"
     r"(?:成|错|反|漏|多|少|丢|歪|了|出|好几遍)", "hái", "孩"),
    (r"(还)(?:没|是要|得再|需要|可以|能不能)", "hái", ""),
    (r"(还)(?:款|钱|债|书|贷|给(?:我|你|他|她)(?:们)?(?=[，。！？、,.!?]|$))", "huán", ""),
    (r"(?:第?[一二两三四五六七八九十几多\d]+|这|那|每|整|单|多|首|末)(行)(?:代码|红字|文字|字幕|数据|命令|小字|文本|日志)", "háng", "航"),
    (r"命令(行)(?!动|为)", "háng", "航"),
    (r"银(行)|各(行)各业", "háng", ""),
    (r"(行)不行|执(行)|运(行)", "xíng", ""),
    (r"(?<![严体负尊])(重)(?:新|试|录|做|放|启|复|来|写|置|跑|渲染|装系统)", "chóng", ""),
    (r"(重)(?:要|量|点|度使用)", "zhòng", ""),
    (r"(少)(?:花点时间|花时间|花|写|调|用|走|买|算|做)", "shǎo", ""),
    (r"(少)(?:年|女|儿)", "shào", ""),
    (r"(?<![子炸炮导核枪飞实气航榴])(弹)(?:出|窗|红字|提示|广告|钢琴|吉他)", "tán", "谈"),
    (r"(弹)(?:幕|药|头|道)|子(弹)", "dàn", ""),
]
RULES = [(re.compile(p, re.I), sound, hint) for p, sound, hint in RULES]
ALIASES = {("调","掉"), ("还","孩"), ("行","航"), ("弹","谈")}


def guide(text, protected):
    """Return engine text, plus per-occurrence notes with offsets in the source string."""
    chars = list(text)
    blocked = {i for m in protected.finditer(text) for i in range(*m.span())}
    hits = []
    for pattern, sound, hint in RULES:
        for match in pattern.finditer(text):
            pos = match.start(match.lastindex)
            if pos in blocked:
                continue
            blocked.add(pos)
            if hint:
                chars[pos] = hint
            if match[0] in ("少花点时间", "少花时间"):
                chars[pos] += "、"
            hits.append(dict(index=pos, phrase=match[0], char=text[pos], reading=sound,
                             hint=chars[pos]))
    return "".join(chars), sorted(hits, key=lambda h:h["index"])


def locate(text, delivery, hits, caps):
    """Anchor to the final paced display. Delivery can have different punctuation."""
    original = [i for i,c in enumerate(text) if c.isalnum()]
    marked = [i for i,c in enumerate(delivery) if c.isalnum()]
    mapping = dict(zip(marked, original))
    aligned = "".join(c["c"] for c in caps)==text
    for hit in hits:
        i = mapping[hit["index"]]
        hit["index"] = i
        if aligned and caps[i]["e"]>caps[i]["s"]:
            hit["at"] = [caps[i]["s"],caps[i]["e"]]
