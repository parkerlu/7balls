"""奇门遁甲模型: 按开奖时刻 (北京时间 21:15, 亥时) 起局, 转盘奇门, 拆补法定局。

起局
  1. 节气: 开奖时刻之前最近的一个节气 (24 节气, 按交节精确时刻)。
  2. 三元 (拆补法): 看当日干支的符头 (最近的甲日或己日), 符头地支为子午卯酉 -> 上元,
     寅申巳亥 -> 中元, 辰戌丑未 -> 下元。节气 + 三元 -> 阴/阳遁第几局。
  3. 地盘: 戊己庚辛壬癸丁丙乙, 阳遁从局数宫顺排, 阴遁逆排 (洛书 1-9 宫)。
  4. 时辰干支 -> 旬首 -> 符首六仪; 符首所在宫的星为值符, 门为值使 (中五宫寄坤二)。
  5. 天盘: 值符星转到时干所在宫, 九星按八宫环转 (天禽随天芮)。
  6. 八门: 值使门从符首宫按时支距旬首的步数飞宫 (阳顺阴逆), 再按八宫环转。
  7. 八神: 值符起于值符星落宫, 阳遁顺转、阴遁逆转。

取数规则 (预注册, 写定后不再修改)
  宫分 = 门 + 星 + 神 + 天盘干
    门: 开 休 生 +1, 死 惊 伤 -1, 杜 景 0
    星: 天辅 天心 天禽 +1, 天任 天冲 +0.5, 天柱 天英 -0.5, 天蓬 天芮 -1
    神: 值符 太阴 六合 九地 九天 +0.5, 腾蛇 白虎 玄武 -0.5
    天盘干为三奇 (乙 丙 丁) +0.5
    中五宫无星门神, 取坤二宫的宫分。
  号码归宫: 宫 = (号码 - 1) mod 9 + 1, 即 1/10/19/28 归坎一, 2/11/20/29 归坤二 ...
  号码分 = 所在宫的宫分; 同分时, 尾数等于时干序数 (甲1 ... 壬9 癸0) 的号码优先,
  再按 (号码 - 日干支序) mod 33 从小到大排列。
  红球: 33 个号码按号码分排序, 前 6 为正向, 后 10 为反向; 蓝球同理 (1-16)。
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache

import numpy as np

STEMS = "甲乙丙丁戊己庚辛壬癸"
BRANCHES = "子丑寅卯辰巳午未申酉戌亥"
RING = [1, 8, 3, 4, 9, 2, 7, 6]                       # 八宫顺时针: 坎 艮 震 巽 离 坤 兑 乾
STAR0 = {1: "天蓬", 8: "天任", 3: "天冲", 4: "天辅", 9: "天英", 2: "天芮", 7: "天柱", 6: "天心", 5: "天禽"}
DOOR0 = {1: "休", 8: "生", 3: "伤", 4: "杜", 9: "景", 2: "死", 7: "惊", 6: "开"}
GODS = ["值符", "腾蛇", "太阴", "六合", "白虎", "玄武", "九地", "九天"]
QIYI = "戊己庚辛壬癸丁丙乙"
YANG = {"冬至": (1, 7, 4), "小寒": (2, 8, 5), "大寒": (3, 9, 6), "立春": (8, 5, 2), "雨水": (9, 6, 3),
        "惊蛰": (1, 7, 4), "春分": (3, 9, 6), "清明": (4, 1, 7), "谷雨": (5, 2, 8), "立夏": (4, 1, 7),
        "小满": (5, 2, 8), "芒种": (6, 3, 9)}
YIN = {"夏至": (9, 3, 6), "小暑": (8, 2, 5), "大暑": (7, 1, 4), "立秋": (2, 5, 8), "处暑": (1, 4, 7),
       "白露": (9, 3, 6), "秋分": (7, 1, 4), "寒露": (6, 9, 3), "霜降": (5, 8, 2), "立冬": (6, 9, 3),
       "小雪": (5, 8, 2), "大雪": (4, 7, 1)}
DOOR_SCORE = {"开": 1, "休": 1, "生": 1, "死": -1, "惊": -1, "伤": -1, "杜": 0, "景": 0}
STAR_SCORE = {"天辅": 1, "天心": 1, "天禽": 1, "天任": .5, "天冲": .5, "天柱": -.5, "天英": -.5, "天蓬": -1, "天芮": -1}
GOD_SCORE = {"值符": .5, "太阴": .5, "六合": .5, "九地": .5, "九天": .5, "腾蛇": -.5, "白虎": -.5, "玄武": -.5}
DRAW_TIME = (21, 15)


def gz_index(gz: str) -> int:
    s, b = STEMS.index(gz[0]), BRANCHES.index(gz[1])
    return (6 * s - 5 * b) % 60


def gz_name(i: int) -> str:
    return STEMS[i % 10] + BRANCHES[i % 12]


def _norm_term(name: str) -> str:
    # lunar_python 对跨年节气用拼音键, 统一成中文
    return {"DONG_ZHI": "冬至", "XIAO_HAN": "小寒", "DA_HAN": "大寒", "LI_CHUN": "立春", "YU_SHUI": "雨水",
            "JING_ZHE": "惊蛰", "DA_XUE": "大雪"}.get(name, name)


@lru_cache(maxsize=None)
def calendar(date: str) -> tuple[str, int, int]:
    """开奖时刻 -> (节气, 日干支序, 时干支序)"""
    from lunar_python import Solar
    d = dt.date.fromisoformat(date)
    lun = Solar.fromYmdHms(d.year, d.month, d.day, *DRAW_TIME, 0).getLunar()
    term = _norm_term(lun.getPrevJieQi(False).getName())
    return term, gz_index(lun.getDayInGanZhi()), gz_index(lun.getTimeInGanZhi())


def _wrap9(p: int) -> int:
    return (p - 1) % 9 + 1


def chart(date: str) -> dict:
    term, day, hour = calendar(date)
    yang = term in YANG
    futou = day - day % 5                                  # 最近的甲日或己日
    yuan = {0: 0, 2: 1, 1: 2}[(futou % 12) % 3]            # 0 上元 1 中元 2 下元
    ju = (YANG if yang else YIN)[term][yuan]
    step = 1 if yang else -1
    earth = {_wrap9(ju + step * i): QIYI[i] for i in range(9)}     # 地盘: 宫 -> 干
    pos = {v: k for k, v in earth.items()}
    xun = hour // 10
    fu_yi = "戊己庚辛壬癸"[xun]
    p0 = pos[fu_yi]
    p0r = 2 if p0 == 5 else p0
    hs = STEMS[hour % 10]
    p1 = pos[fu_yi if hs == "甲" else hs]
    p1 = 2 if p1 == 5 else p1
    # 天盘九星
    sh = RING.index(p1) - RING.index(p0r)
    stars, heaven = {}, {}
    for i, p in enumerate(RING):
        src = RING[(i - sh) % 8]
        stars[p] = [STAR0[src]] + (["天禽"] if src == 2 else [])
        heaven[p] = [earth[src]] + ([earth[5]] if src == 2 else [])
    # 八门
    p2 = _wrap9(p0 + step * (hour % 10))
    p2 = 2 if p2 == 5 else p2
    shd = RING.index(p2) - RING.index(p0r)
    doors = {p: DOOR0[RING[(i - shd) % 8]] for i, p in enumerate(RING)}
    # 八神
    k = RING.index(p1)
    gods = {RING[(k + step * j) % 8]: GODS[j] for j in range(8)}
    return {"term": term, "yang": yang, "yuan": "上中下"[yuan], "ju": ju, "day": gz_name(day), "hour": gz_name(hour),
            "zhifu": STAR0[p0r] if p0 != 5 else "天禽", "zhishi": DOOR0[p0r] + "门",
            "earth": earth, "heaven": heaven, "stars": stars, "doors": doors, "gods": gods,
            "key": f"{'阳' if yang else '阴'}{ju}局{gz_name(hour)}时"}


def palace_scores(c: dict) -> dict[int, float]:
    sc = {}
    for p in RING:
        s = DOOR_SCORE[c["doors"][p]] + sum(STAR_SCORE[x] for x in c["stars"][p]) + GOD_SCORE[c["gods"][p]]
        s += .5 * sum(1 for g in c["heaven"][p] if g in "乙丙丁")
        sc[p] = s
    sc[5] = sc[2]
    return sc


def numbers(c: dict, K: int) -> list[int]:
    """按预注册规则对 1..K 排序, 最好的在前。"""
    sc = palace_scores(c)
    hs = (STEMS.index(c["hour"][0]) + 1) % 10
    day = gz_index(c["day"])
    return sorted(range(1, K + 1), key=lambda n: (-sc[_wrap9(n)], (n % 10) != hs, (n - day) % 33))


def predict(date: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """返回 (p_red[33], p_blue[16], chart): 概率只用来排序, 按排名线性递减。"""
    c = chart(date)
    out = []
    for K, total in ((33, 6.0), (16, 1.0)):
        order = numbers(c, K)
        w = np.empty(K)
        for r, n in enumerate(order):
            w[n - 1] = 1.0 + 0.1 * (K - 1 - r) / (K - 1)     # 名次越前权重略高
        out.append(w / w.sum() * total)
    return out[0], out[1], c


def describe(c: dict) -> list[dict]:
    """九宫格展示用: 宫序 4 9 2 / 3 5 7 / 8 1 6。"""
    names = {1: "坎一", 2: "坤二", 3: "震三", 4: "巽四", 5: "中五", 6: "乾六", 7: "兑七", 8: "艮八", 9: "离九"}
    sc = palace_scores(c)
    cells = []
    for p in (4, 9, 2, 3, 5, 7, 8, 1, 6):
        if p == 5:
            cells.append({"p": 5, "name": names[5], "earth": c["earth"][5], "score": sc[5]})
        else:
            cells.append({"p": p, "name": names[p], "star": "/".join(c["stars"][p]), "door": c["doors"][p] + "门",
                          "god": c["gods"][p], "heaven": "".join(c["heaven"][p]), "earth": c["earth"][p], "score": sc[p]})
    return cells
