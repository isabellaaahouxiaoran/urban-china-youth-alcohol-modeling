#!/usr/bin/env python3
"""
classify_corpus.py (v2 — QA-calibrated)
=======================================
Deterministic, auditable 5-layer taxonomy classifier, commercial soft-ad auditor,
and statistical summary generator for the BASIS International School Shenzhen
teenage alcohol discourse corpus (Stage 1 merged corpus: N = 3,363 records).

Constraints:
- Pure Python 3.14 standard library + NumPy ONLY (no scipy, pandas, sklearn, jieba).
- Reproducible (fixed seed=2026 for 10% stratified human validation sample).
- Strict PII compliance: never outputs raw usernames/handles/phones/schools.

Outputs written to OUTPUT_DIR:
  1. classified_corpus.csv
  2. clean_organic_corpus.csv
  3. relevant_all_corpus.csv
  4. human_validation_sample_10pct.csv
  5. classification_summary.json
"""

from __future__ import annotations

import collections
import csv
import json
import math
import os
import random
import re
from typing import Dict, List, Tuple

import numpy as np

INPUT_CSV = (
    "./"
    "02_text_svd_analysis/large_corpus_analysis/merged_all_corpus.csv"
)
MERGE_AUDIT_JSON = (
    "./"
    "02_text_svd_analysis/large_corpus_analysis/merge_audit.json"
)
OUTPUT_DIR = (
    "./"
    "02_text_svd_analysis/large_corpus_analysis/subagent_1_taxonomy"
)

THEMES = [
    "T01_Family_Festival_Initiation",
    "T02_Anti_Jiuzhuo_Obedience_Rejection",
    "T03_Peer_Party_KTV_Conformity",
    "T04_LowABV_Sweet_Tipsy_Lifestyle",
    "T05_Academic_Cognitive_SelfMedication",
    "T06_Emotional_Escapism_Coping",
    "T07_Early_Onset_Dependence_Trajectory",
    "T08_Acute_Harm_Safety_Consequences",
    "T09_Chronic_Neuro_Health_Risk",
    "T10_Law_Enforcement_Policy_Gap",
    "T11_Mocktail_Sober_Substitution",
    "T12_Rebellion_Identity_Coolness",
]

CONTENT_TYPES = [
    "organic_alcohol_discourse",
    "commercial_soft_ad",
    "clinical_edu_popsci",
    "off_topic_noise",
]

AGE_FOCUSES = [
    "adolescent_direct",
    "college_young_adult",
    "parental_intergenerational",
    "general_adult_or_cultural",
    "na",
]

STANCES = [
    "normalizing_pro",
    "ambivalent_pragmatic",
    "critical_anti_coercion",
    "harm_warning_recovery",
    "neutral_informational",
    "na",
]

RISK_LEVELS = [
    "none",
    "acute_behavioral_only",
    "chronic_neuro_organ_only",
    "both_acute_and_chronic",
    "na",
]


# =============================================================================
# 1. OFF-TOPIC NOISE DETECTION (LAYER 1A)
# =============================================================================

EN_OFF_TOPIC_FULL_THREADS = {
    # Original Stage-1 off-topic threads (EN_0001..EN_1696)
    "7yo Daughter is obese....what can we do?",
    "I was called an almond mom",
    "UPDATE I might still have to be homeschooled for 9th grade but likely not for 10th!",
    (
        "Hello, r/Teenagers. Teacher here. I wanted to give you an honest accounting of "
        "which annoying parts of remote learning (turning on mics, cameras, dress code, etc.) "
        "are real and which ones are bullshit."
    ),
    (
        "I became a legal adult when I 16 years old. If you or someone you know lives in an "
        "abusive household, this is your ticket out. This is a detailed guide to emancipation, "
        "and my story. You don’t have to wait until you’re 18 to stop living a shitty life."
    ),
    (
        "I'm by no means a teenager, I'm married with kids and lurk mostly on this sub because "
        "you kids are inspiring in a lot of cases. But I just wanted to stop by to remind you "
        "all of some things that I wish someone had told me growing up--"
    ),
    (
        "I am in my last hour as a teenager. I wanted to pour my heart out to you all and "
        "give some advice that I have learned. I hope this helps you"
    ),
    "STOP SEXUALIZING TEENAGE GIRLS",
    "I will be turning 20 in an hour. Farewell r/teenagers",
    (
        "One of the most stressful things to do as a teenager is sneaking downstairs in the "
        "middle of the night for a drink or a snack. Wish me luck!"
    ),
    "How do you respond to peer pressure coming from large social groups?",
    "Underage drinking is cool but...",  # 2 flame-war insult comments with zero alcohol content
    "What did you do because of peer pressure?",  # troll joke + generic non-alcohol reply
    # Newly added Stage-1 full-export off-topic threads (EN_1697..EN_3989)
    "Daughter (15f) very embarrassed because her teacher refused to let her go to the toilet",
    "I'm about to be homeless. What do I need to know? What is some good advice? Please help. (I am not asking for your money, I need genuine advice)",
    "Dad destroyed my 2000$ PC",
    "Debunking transphobic and ignorant misinformation on this god-forsaken subreddit.",
    "a person in my grade killed themselves today",
    "My non- American ass waiting to hear all the stories about drugs and guns 🍿🤏👁️👄👁️",
    "i hate my country.",
    "So... Trump's brother just died, and I just have to say something :|",
    "Let teens express themselves ffs",
    "Girls like boys who are... (Guide for boys)",
    "How do I bypass these rules from my strict mom",
    "I found out that my 10 year old brother is homophobic today!!!",
    "19F please don’t end up like me.",
    "My “stepmom” just gave me this",
    "I'm a substitute teacher and I'm here to answer your questions about teachers, education, school, or whatever! AMA!",
    "Do yall got any scars and how'd you get them",
    "I'm an adult who works with youth and I would like some input.",
    "GUYS I PULLED HER",
    "The amount of racism to Asian people has to stop.",
    "Hi from Ukraine",
    "I hate my family, being at home",
    "(PLEASE READ) Being a furry isn't bad.",
    "Well r/teenagers, it’s been a fun ride. After today I will officially be 20 years old. To celebrate the milestone, here’s 20 bits of advice I wish I had when I had just become a teenager (turning 13)",
    "I'm a prior-service enlisted Military Intelligence Systems Maintainer/Integrator, and /r/Army mod. Ask me anything about being enlisted, service in the U.S. Army, or anything else!",
    "I turned 20 this weekend. This will be my last post on this subreddit. It is all of the useful advice I wish I was told when I became a teenager. So long!",
    "Let’s start strong ❤️",
    "I've become a god at my school.",
    "List of the shit we've been through (so far) in 2020",
    "What to do if parents never let you go to parties even after 16?",
    "The people who didnt party in highschool, what did you do instead?",
    "Transphobic unemployed Karen is back at my school",
    "High School Peer Pressure",  # about pressure to attend university
    "[Advice] How do I resist peer pressure?",  # marijuana/bong only
    "How I lost my virginity to a trap",
    "bartending is hard work",  # roleplay/meme thread
    "If you could choose the next evolutionary step for Humans, what would it be?",
    "My family members have low IQ (trying not to be rude) and I am having trouble dealing with it, anybody else in my shoes?",
    "Having anxiety about husband spanking our son",
    "How to get a girlfriend: Advice from a girl.",
    "Responding to hate on the internet (my story)",
    "Y'all remember that game in school where every one has to say a word in order to create a story? Lets do that",
    "My parents don’t let me drink coffee at home",
    "What happened at family dinner that you will never forget?",
    "Advice for teens from a young adult",
    "For the teens with jobs who only have adult co workers, do you socialize with them?",
    "Teenagers having sex needs to stop. Like now.",
    "[Mod] Coronavirus Megathread",  # hand-sanitizer alcohol collision
    "31 pieces of advice that I have learned during my time as a teenager (19 now).",
    "Hey kids, here's some financial advice from a 30 Y.O",
    "I'm 25. Please don't make my mistakes.",
    "Info for both boys and girls...",
    "Question to drinking/party teens",  # dictionary definition meme
    "Welp, I'm officially 20 years old as of today, thus, I am leaving this subreddit. Here are a few tips.",
    "OH MY GOD I JUST REALIZED SOMETHING IM REALLY EXCITED ABOUT",
    "fuck all of you who pretend to care about mental health",
}

EN_MIXED_TANGENTIAL_THREADS = {
    # Original mixed threads (EN_0001..EN_1696)
    (
        "From foodstamps to Porn Cinemas. Foreign redditors, what can we teach the "
        "North Americans about our childhoods? I'll start..."
    ),
    (
        "Soon, I will be turning 20. In my teenage years, I faced it all: drug addiction, "
        "heartbreak, depression, pregnancy, and more. Here's my advice to you."
    ),
    # Newly added mixed threads (EN_1697..EN_3989)
    "Reddit, My dad wants one of my kidneys and I don't know what to do..",
    "As a 22 year old former teenager, please, please, please stay away from Weed/Pot",
    "Adults, why would you recommend teenagers to avoid partying?",
    "TEEN 2.0 BOOK ON YOUTH RIGHTS.",
    "Humanity is so fucked up..",
}

EN_SUBSTANTIVE_ALC_IN_MIXED = re.compile(
    r"\b("
    r"underage drinking|drinking underage|buy alcohol|blue laws|"
    r"alcohol as long as it's legal|while they were drinking|"
    r"if they ever are drunk|drunk friend|drive.*drunk|drunk.*drive|"
    r"alcohol|alcoholic|alcoholism|booze|binge drinking|alcohol withdrawal|"
    r"hardcore drinker|drink even socially|al-?anon|smirnoff|vodka|whiskey|beer|"
    r"drinking too much|drinking all the time|drinking and smoking|drinking age|"
    r"dui|dwi|drank way too much|drank a little|getting wasted|start drinking|never start drinking"
    r")\b",
    re.I,
)

EN_REDACTED_RE = re.compile(
    r"(The text of this post has been removed and replaced.*via Redact|"
    r"^\[removed\]$|^\[deleted\]$)",
    re.I,
)

EN_PURE_TANGENT_RE = re.compile(
    r"(^antidepressants don't actually help in the long run|"
    r"^we don't exactly know what depression is or how to chemically treat it|"
    r"^i doubt everyone dislikes you\. when i was in highschool i was a loser|"
    r"^if theres anybody this sub loves, its this guy\. he really does make the world better\.|"
    r"^ah my bad, youre right i thought you were op\. simple mistake|"
    r"^lol suppose its fine when you make assumptions but other people can't)",
    re.I,
)

ZH_ALC_STRONG_RE = re.compile(
    r"(酒|微醺|醉|酿|啤|茅台|五粮液|汾酒|剑南春|泸州老窖|二锅头|牛栏山|江小白|小郎酒|劲酒|"
    r"锐澳|RIO|强爽|梅见|果立方|乌苏|百威|雪花|青岛|真露|三得利|和乐怡|1664|科罗娜|喜力|嘉士伯|"
    r"伏特加|威士忌|鸡尾酒|金酒|朗姆|白兰地|龙舌兰|野格|百利甜|莫吉托|香槟|起泡酒|莫斯卡托|"
    r"清酒|烧酒|米酒|黄酒|果酒|梅酒|柚子酒|甜酒|精酿|调酒|特调|干杯|劝酒|敬酒|挡酒|拒酒|陪酒|逃酒|"
    r"宿醉|酗酒|戒酒|酒精|乙醇|上头|小酌|独酌|酒桌|酒局|酒量|酒驾|断片|买醉|酒鬼|酒蒙子|酒瘾|酒品|"
    r"酒吧|清吧|夜店|夜场|蹦迪|喝9|喝9️⃣|🍷|🍺|🍻|🍸|🥂|🥃|🍾|早咖晚酒|日咖夜酒|ALDH2|乙醛|"
    r"一口闷|干了|喝大了|喝高|喝吐|喝晕|喝多|喝醉|喝少|喝点|喝酒|饮酒|不喝酒|别喝酒|少喝酒|"
    r"陪着你喝|没喝几瓶|喝完.*去|喝了两|喝了半|喝一瓶|喝一杯|喝两口|提一杯|敬您一杯|敬你一杯|喝着玩)",
    re.I,
)

ZH_CONTEXT_BANQUET_RE = re.compile(
    r"(敬.*杯|干杯|举杯|碰杯|推杯换盏|服从性测试|不给面子|糟粕.*文化|酒桌|"
    r"喝两杯|喝一点|喝多了|喝得|喝不动|吐完.*吊水|一斤半.*吐|不敢再劝|"
    r"劝你|被逼.*喝|不喝就|以茶代酒|头孢|喝白开水|喝饮料)",
    re.I,
)

ZH_SKINCARE_ZAOC_RE = re.compile(
    r"(干敏皮|护肤科普|视黄醇|A醇|刷酸|抗老.*早[cC]晚[aA]|早[cC]晚[aA].*抗老|屏障弱)",
    re.I,
)
ZH_PUZZLE_OFFTOPIC_RE = re.compile(r"(TKX\s*PUZZLE|500片.*#拼图|#我的拼图日常)", re.I)
ZH_BRAINFOG_NOT_ALC_RE = re.compile(
    r"不是你真的[“\"]醉了[”\"]，而是大脑处在一种低唤醒\s*\+\s*注意力游离", re.I
)
ZH_LITERARY_NOISE_RE = re.compile(r"李白劝酒诗的风格.*写作耽误学习", re.S)
ZH_SMOKING_ONLY_RE = re.compile(
    r"(吸烟|抽烟|禁烟|戒烟|烟草|尼古丁|尼古拉|烟烟烟)", re.I
)


def is_off_topic(row: dict) -> Tuple[bool, str]:
    lang = row["language"]
    title = row["title_clean"]
    text = row["text_clean"]
    combined = f"{title} {text}"
    q = row["query_cluster"]
    is_sc = row["is_search_card"].lower() == "true"

    if lang == "en":
        if EN_REDACTED_RE.search(text.strip()):
            return True, "en_redacted_or_deleted"
        if title in EN_OFF_TOPIC_FULL_THREADS:
            return True, "en_off_topic_thread"
        if title in EN_MIXED_TANGENTIAL_THREADS:
            # Keep original 2 mixed threads on exact original strict criteria so EN_0001..EN_1696 stay consistent
            if title in {
                "From foodstamps to Porn Cinemas. Foreign redditors, what can we teach the North Americans about our childhoods? I'll start...",
                "Soon, I will be turning 20. In my teenage years, I faced it all: drug addiction, heartbreak, depression, pregnancy, and more. Here's my advice to you.",
            }:
                if re.search(
                    r"\b(underage drinking|drinking underage|buy alcohol|blue laws|alcohol as long as it's legal|while they were drinking|if they ever are drunk|drunk friend|drive.*drunk|drunk.*drive)\b",
                    text,
                    re.I,
                ):
                    return False, ""
                return True, "en_mixed_thread_no_substantive_alcohol"
            if EN_SUBSTANTIVE_ALC_IN_MIXED.search(text):
                return False, ""
            return True, "en_mixed_thread_no_substantive_alcohol"
        if EN_PURE_TANGENT_RE.search(text.strip()):
            return True, "en_subthread_non_alcohol_tangent"
        return False, ""

    # Chinese explicit off-topic checks
    if ZH_SKINCARE_ZAOC_RE.search(combined):
        return True, "zh_skincare_zaocwana"
    if ZH_PUZZLE_OFFTOPIC_RE.search(combined):
        return True, "zh_puzzle_product_noise"
    if ZH_BRAINFOG_NOT_ALC_RE.search(text):
        return True, "zh_non_alcohol_brainfog_metaphor"
    if ZH_LITERARY_NOISE_RE.search(text):
        return True, "zh_literary_poem_noise"

    has_alc = bool(ZH_ALC_STRONG_RE.search(text))
    title_has_alc = bool(ZH_ALC_STRONG_RE.search(title))

    if not is_sc:
        if not has_alc and not title_has_alc:
            if ZH_SMOKING_ONLY_RE.search(combined):
                return True, "zh_smoking_only_no_alcohol"
            return True, "zh_no_alcohol_in_title_or_text"
        if ZH_SMOKING_ONLY_RE.search(combined) and not has_alc and not re.search(
            r"(酒|微醺|醉|啤|饮酒|喝9)", title
        ):
            return True, "zh_smoking_only_no_alcohol"
        return False, ""

    # Zhihu search cards: must validate alcohol/banquet relevance from text_clean itself
    if has_alc:
        return False, ""
    if ZH_CONTEXT_BANQUET_RE.search(text):
        return False, ""
    if q == "Q1" and re.search(r"(夜场|耍酷|跟风|叛逆|模仿|装成熟|装酷|长成大人)", text) and not ZH_SMOKING_ONLY_RE.search(text):
        return False, ""
    if q == "Q3" and re.search(r"(糟粕|服从性|迎合|不给面子|饭局|提一杯|文化延续)", text):
        return False, ""
    if ZH_SMOKING_ONLY_RE.search(text):
        return True, f"zh_search_card_{q}_smoking_only"
    return True, f"zh_search_card_{q}_no_alcohol_context"


# =============================================================================
# 2. COMMERCIAL SOFT-AD AUDIT (LAYER 1B)
# =============================================================================

COMMERCIAL_RULES_ZH: List[Tuple[str, re.Pattern, int]] = [
    ("ecom_ad_card_buy", re.compile(r"(广告\s+\S+.{0,80}(?:京东|淘宝|天猫|¥|去购买)|(?:京东|淘宝|天猫)\s*¥\s*\d+(?:\.\d+)?\s*去购买)", re.I), 1),
    ("ecom_affiliate_url", re.compile(r"(s\.click\.taobao\.com|item\.m\.jd\.com|product\.dangdang\.com|jd\.com/product)", re.I), 1),
    ("tmall_campaign_promo", re.compile(r"(天猫正当红|满\d+\s*[减\-➖]\s*\d+|秒杀活动|抢购世界名酒|下方链接|点这个链接买)", re.I), 1),
    ("store_shop_promo", re.compile(r"(店铺[：:]\s*\S+|酒风网|门店产品以低度果酒.{0,40}优质选择|开了一个.{0,8}云酒馆.{0,20}私信|微信小程序[“\"]半桶调酒[”\"]|喝点Enjoy\s*Drinks)", re.I), 1),
    ("brand_collab_sponsor", re.compile(
        r"(百威赞助世界杯|ABSOLUT\s*×|国泰品牌特饮|四川光良酒业有限公司|通葡股份出品|"
        r"红石酒庄.{0,60}破损包赔|西鸽酒庄.{0,60}代表酒庄|美酒推荐到此结束.{0,20}有意向|"
        r"作为中华清酒鲸裕，我们认为)",
        re.I,
    ), 1),
    ("b2b_trade_press_release", re.compile(r"(为了满足终端的需求|满足终端消费需求|专为年轻人打造的低度酒，讲述年轻人酒桌新故事)", re.I), 1),

    # Astroturfed fruit-wine SEO campaigns in Zhihu Q5
    ("campaign_molizun_brand", re.compile(r"魔力樽", re.I), 1),
    ("campaign_molizun_21deg_template", re.compile(
        r"(酒精度[：:]\s*21%vol.{0,25}净含量|"
        r"加强型果酒.{0,40}21度|21度.{0,25}加强型果酒|"
        r"度数.{0,6}21度.{0,30}年轻人刚刚好|"
        r"21度酒精度.{0,20}大学生刚好|"
        r"推荐一款.{0,12}(?:高度)?果酒.{0,20}(?:酒精度|度数)?21度|"
        r"推荐一款，度数21度)",
        re.I,
    ), 1),
    ("campaign_seo_boilerplate", re.compile(
        r"(啤酒胀肚.{0,6}白酒辣口.{0,12}果酒(?:刚好|恰是)能满足|"
        r"果酒刚好能满足年轻人，微醺放松的绝佳选择|"
        r"饮而微醺.{0,4}微醉而不伤|"
        r"我们既要奶茶的甜美幸福，又要酒精刺激神经带来的快感)",
        re.I,
    ), 1),
    ("campaign_pulang_seeding", re.compile(r"璞浪(?:梅酒|茶果酒)", re.I), 1),
    ("campaign_huayuhuaqi_seeding", re.compile(r"花与花柒", re.I), 1),
    ("campaign_beirui_seeding", re.compile(r"(贝瑞甜心果酒|贝瑞\s*微醺果酒礼盒|贝瑞的这款微醺果酒)", re.I), 1),
    ("campaign_chengyan_seeding", re.compile(r"赪颜冰梅酒|选赪颜", re.I), 1),
    ("campaign_xijiang_seeding", re.compile(r"西江梅酒|西江酒厂|黄氏酒厂|淘无忧", re.I), 1),
    ("campaign_yayatu_seeding", re.compile(r"伢伢兔(?:青梅酒|西柚酒)", re.I), 1),
    ("campaign_niche_zhihu_q5_seeding", re.compile(
        r"(平行宇宙蜜桃乌龙茶金酒|拾黛安娜山楂酒|克巴勒半甜葡萄酒|Belong起泡果酒|"
        r"紫言冰葡萄酒|白雪姬荔枝酒|壹树花莫斯卡托|西塘.{0,10}苹果酒体验分享|"
        r"木菓子奇异果果酒|梅什么青梅酒|洋河映夏|丹东草莓100%原果发酵.{0,20}万能草莓基酒|"
        r"天使之手.{0,30}酒精度[:：]\s*5%vol|益富申洛郎|烟小飘)",
        re.I,
    ), 1),
    ("affiliate_roundup_hub", re.compile(
        r"(欢迎点赞、收藏，关注我.{0,20}笔芯|"
        r"篇幅有限，有哪些性价比高的葡萄酒，请参考|"
        r"这篇微醺的推荐，不知道你醉了没.{0,20}记得给小恐龙一个爱心)",
        re.I,
    ), 1),

    # Coordinated Xiaohongshu micro-brand SKU seeding network & venue/brand promo
    ("xhs_microbrand_sku_network", re.compile(
        r"(长白晴空|长乐晴空|帕蒂天使|酒心派|奇奇与乔恩|波多拉甜红|幸福波蒂|罗密尔(?:高泡|半甜)|"
        r"山竹冰茉莉|山竹荔枝冰|山竹冰荔枝|(?:二|四)代小白花|晕fufu|蓝理苹果味|RI轻享冰酒)",
        re.I,
    ), 1),
    ("xhs_venue_or_product_promo", re.compile(
        r"(#100家探店计划|📍Shift\s*Cafe\s*&\s*Bar|瑞幸产品经理.{0,30}虎斑橘和苹果碰)",
        re.I,
    ), 1),

    # Tier-2 secondary commercial copywriting markers
    ("soft_spec_sheet_copy", re.compile(r"(净含量[：:]?\s*\d+ml|配料表[：:]|酒精度[：:]\s*\d+(?:\.\d+)?%vol)", re.I), 2),
    ("soft_0add_marketing", re.compile(r"(0添加|零添加|0\s*糖\s*0\s*卡|0勾兑|不勾兑不添加|纯酿造\d+ml)", re.I), 2),
    ("soft_cta_copy", re.compile(r"(姐妹们直接冲|闭眼入|放心入就对了|强烈推荐！！！|建议收藏|按需选|官方直营|性价比拉满)", re.I), 2),
    ("soft_brand_catalog_list", re.compile(r"(1\.?\s*[^\n]{2,15}(?:酒|梅酒|葡萄酒).{10,120}2\.?\s*[^\n]{2,15}(?:酒|梅酒|葡萄酒))", re.S), 2),
]

COMMERCIAL_RULES_EN: List[Tuple[str, re.Pattern, int]] = [
    ("en_promo_code_affiliate", re.compile(r"\b(promo code|discount code|use code \w+|affiliate link|sponsored post|shop now|buy now at)\b", re.I), 1),
]


def detect_commercial_ad(row: dict) -> Tuple[bool, List[str]]:
    lang = row["language"]
    combined = f"{row['title_clean']}\n{row['text_clean']}"
    q = row["query_cluster"]

    signals: List[str] = []
    tier1 = 0
    tier2 = 0

    rules = COMMERCIAL_RULES_ZH if lang == "zh" else COMMERCIAL_RULES_EN
    for name, pat, tier in rules:
        if pat.search(combined):
            signals.append(name)
            if tier == 1:
                tier1 += 1
            else:
                tier2 += 1

    is_consumer_critique = bool(
        re.search(
            r"(广子别来|避雷|踩雷|洗洁精味|全特么是勾兑|别信.{0,8}养颜|别买前几个推荐|那几个做推广的|纯自费|后悔死我了|求推荐|有什么.{0,12}推荐吗)",
            combined,
        )
    )
    if tier1 >= 1:
        if is_consumer_critique and not any(
            s in signals
            for s in ("ecom_ad_card_buy", "ecom_affiliate_url", "tmall_campaign_promo", "campaign_molizun_brand")
        ):
            return False, signals
        return True, signals

    if lang == "zh" and q == "Q5" and tier2 >= 2 and not is_consumer_critique:
        return True, signals

    return False, []


# =============================================================================
# 3. CLINICAL / EDUCATIONAL / POPULAR-SCIENCE DETECTION (LAYER 1C)
# =============================================================================

ZH_EDU_STRONG_AUTHORITY_RE = re.compile(
    r"(柳叶刀|Lancet|Nature\s*Communications|Addiction\s*Biology|Gut\s*Microbes|"
    r"American\s*journal\s*of\s*psychiatry|AJP:|JAMA|WHO|世界卫生组织|世卫组织|IARC|"
    r"牛津大学|斯坦福大学|哈佛|厦门大学.{0,15}研究人员|河北医科大学|阜外医院|SRI国际健康科学中心|"
    r"上海市精神卫生中心|徐一峰|大卫[·•]纳特|大卫[·•]罗布森|BBC/盖蒂|"
    r"主任医师|主治医师|精神科医生|精神科.{0,8}蒙华庆|营养师|实习律师.{0,20}案件回顾|"
    r"医生想提醒你|神经科学揭示|神经科学早就揭示|脑科学|世界精神健康日|"
    r"《中华人民共和国未成年人保护法》|《预防未成年人犯罪法》|"
    r"PMID:|参考文献|本文转自|转载[：:]|酒的科学\d+|#医学科普|#健康科普|#好心情心理咨询)",
    re.I,
)

ZH_EDU_STRUCTURAL_RE = re.compile(
    r"(研究发现|研究表明|研究显示|多项研究证实|科学家们发现|专家认为|医学标准|临床|"
    r"数据表明|数据来源/|γ-氨基丁酸|GABA|苯二氮卓|皮质醇水平|劫持奖励机制|"
    r"安全剂量为零|安全线为0|一[类级]致癌物|ALDH2|rs671|乙醛脱氢酶|前额叶皮层|海马体|"
    r"白质的完整性|执行功能测试|中枢神经系统|神经递质|神经调控机制|杏仁核|Menin|REM睡眠|睡眠结构破坏|血脑屏障|"
    r"酒精使用障碍|酒精中毒分兴奋期|危险信号包括|恢复时间线|长期认知风险|"
    r"[一二三]、.{2,24}\s|（[1-4]）.{2,24}|Part\s*1[：:]|01\s+\S+|第一[、，].{4,40}第二[、，]|"
    r"1[、\.].{4,40}2[、\.].{4,40}3[、\.]|①.{4,40}②.{4,40}③)",
    re.S,
)

ZH_PERSONAL_STORY_RE = re.compile(
    r"(我爸|我妈|我爷爷|我奶奶|我老公|我对象|我舍友|我室友|我朋友|我哥们|我同桌|"
    r"本人(?:1[0-9]|高[一二三]|大[一二三四]|研[一二])|我是高[一二三]|我是大[一二三四]|"
    r"我高三|我高中|我初中|我喝醉|我第一次喝|昨天晚上|昨晚|上次我|我以前|"
    r"心血来潮问deepseek|自述[：:]酒鬼|我从本周一开始戒|今天真不该喝|"
    r"我喝完|我喝了|喝了一瓶|喝了半罐|睡不着就喝|哈哈哈哈|卧槽|妈的|傻逼|无语|"
    r"肯定是有的，但还是适量吧)",
    re.I,
)

ZH_EDU_TITLE_RE = re.compile(
    r"(青少年饮酒$|青少年酒精滥用动机|为什么小朋友绝对不能喝酒|劝未成年喝酒不是爱|"
    r"喝酒就伤肝？错|你以为酒精助眠？真相|喝9不止伤肝|饮酒酿悲剧！未成年人饮酒责任谁来担|"
    r"每天喝一点，有益健康？|微醺学习：虚假的高效|易焦虑体质避雷tips|"
    r"当代大学生不抽烟不喝酒靠什么解压|为何我们借酒消愁|抑郁的人5种上瘾行为|"
    r"ADHD：喝酒让我变得专注了|借酒消愁只能愁更愁|酒精中毒的危险信号是什么|"
    r"青少年饮酒的长期认知风险|喝酒伤脑？酒精危害大脑|神经科学揭示|酒精对大脑的影响|"
    r"喝酒不分多少，越喝脑子越小|牛津大学：每天喝40ml|喝酒脸红的人天塌了|"
    r"酒类 安全剂量为零|会让你变笨的4类食物|喝酒不伤身的医学标准|宿醉脑雾恢复时间表|"
    r"这一“微醺饮品”爆火，却对女性危害更大|喝一口没事？.*酒精如何伤害|"
    r"AJP:|转载：为什么酒精对年轻人的大脑如此危险|酒的科学|少喝点也不行：孩子饮酒|"
    r"未成年人喝酒的危害|为什么不建议未成年人饮酒)",
    re.I,
)

EN_EDU_POPSCI_RE = re.compile(
    r'(^"No, beer is not good for depression\. Alcohol is a depressant|'
    r"nih\.gov/alcohols-effects-health|"
    r"cdc\.gov/alcohol|"
    r"who\.int/.*alcohol)",
    re.I,
)


def is_clinical_edu_popsci(row: dict) -> bool:
    lang = row["language"]
    title = row["title_clean"]
    text = row["text_clean"]
    combined = f"{title}\n{text}"
    q = row["query_cluster"]
    is_sc = row["is_search_card"].lower() == "true"

    if lang == "en":
        if EN_EDU_POPSCI_RE.search(text):
            if re.search(r"\b(I was just looking at a post on this sub|I'm a teenager|my parents)\b", text, re.I):
                return False
            return True
        return False

    # Exclude casual opinion answers (e.g. ZH_0685)
    if ZH_PERSONAL_STORY_RE.search(text) and not re.search(r"(数据来源/.*主任医师|PMID:|《柳叶刀》)", text):
        return False

    if not is_sc and ZH_EDU_TITLE_RE.search(title):
        if title in {"未成年人喝酒的危害", "为什么不建议未成年人饮酒？", "喝酒会变笨么，为什么大人不给小孩子喝酒就说喝酒会变笨?"}:
            if ZH_PERSONAL_STORY_RE.search(text) and not ZH_EDU_STRONG_AUTHORITY_RE.search(text):
                return False
        if re.search(r"心血来潮问deepseek", text):
            return False
        return True

    auth_hits = len(ZH_EDU_STRONG_AUTHORITY_RE.findall(combined))
    struct_hits = len(ZH_EDU_STRUCTURAL_RE.findall(text))
    is_personal = bool(ZH_PERSONAL_STORY_RE.search(text))

    if re.search(r"(《中华人民共和国未成年人保护法》|《未成年人保护法》第.{1,5}条|禁止向未成年人出售烟酒.{0,20}经营者应当)", text) and not is_personal:
        return True

    if auth_hits >= 1 and struct_hits >= 1 and not is_personal:
        return True
    if auth_hits >= 2 and not is_personal:
        return True

    # Neuro-psychology / GABA / dopamine structured explainers in Q6
    if q == "Q6" and not is_personal and struct_hits >= 2 and re.search(
        r"(γ-氨基丁酸|GABA|多巴胺|前额叶|杏仁核|皮质醇|苯二氮卓|酒精使用障碍)", text
    ):
        return True

    if q in {"Q1", "Q2", "Q6", "Q7"} and not is_personal:
        if struct_hits >= 3 and re.search(
            r"(大脑发育|神经系统|肝功能|胃黏膜|智力发育|酒精对(?:未成年|儿童|青少年|大脑|人体)|"
            r"精神活性物质|成瘾机制|多巴胺|神经递质|酒精依赖|脑萎缩|致癌|安全剂量)",
            text,
        ):
            return True
        if is_sc and re.search(
            r"(下面来看看酒精对未成年人的危害|首先酒中的酒精的刺激性对肝、胃伤害最大|"
            r"青少年饮酒的危害|未成年人饮酒的危害|儿童喝酒.{0,20}第二[、，]|"
            r"酒精作为一种精神活性物质|大脑正处于发育.*伤害|不可逆的智力发育迟缓)",
            text,
        ):
            return True

    return False


# =============================================================================
# 4. LAYER 3: 12-THEME WEIGHTED LEXICON SCORING (QA-REFINED)
# =============================================================================

THEME_LEXICONS: Dict[str, List[Tuple[float, re.Pattern]]] = {
    "T01_Family_Festival_Initiation": [
        (3.5, re.compile(r"(过年|春节|年夜饭|大年三十|走亲戚|家庭聚会|家庭聚餐|团圆饭|拜年|初一|初二|家宴)", re.I)),
        (3.5, re.compile(r"(亲戚.{0,12}(?:喂酒|给.*孩子.*喝|逗孩子|抿一口|劝酒)|蘸酒|筷子沾酒|长辈.{0,10}劝酒|家长.{0,12}让.*孩子.*敬酒|添酒倒水)", re.I)),
        (2.8, re.compile(r"(爸妈|父母|爸爸|妈妈|老爸|老妈|爷爷|奶奶|外公|外婆|舅舅|叔叔|姑父|公公|亲戚|长辈|家人|一家人)", re.I)),
        (3.5, re.compile(r"\b(holiday|thanksgiving|christmas|family dinner|family holiday|family gatherings?|in-laws|with family|my parents|own parents|mom|dad|mother|father|stepmother|husband|wife|partner|my son|my daughter|teen daughter|teenage son|tween|our child|our son)\b", re.I)),
        (3.2, re.compile(r"\b(parents offered|parents let|parents said i could|wine at dinner|family's drinking|drank infront of my parents|parental|raised by|what did your parents do|natural consequences)\b", re.I)),
    ],
    "T02_Anti_Jiuzhuo_Obedience_Rejection": [
        (5.0, re.compile(r"(酒桌文化|服从性测试|酒桌规矩|酒桌礼仪|酒桌话术|酒桌潜规则|敬酒文化|劝酒文化|酒局文化|拒绝酒桌)", re.I)),
        (4.8, re.compile(r"(不喝(?:酒)?就是不给面子|不给我面子|不给面子|给你面子|面子.*劝酒|看不起我|感情深一口闷|人情世故|糟粕|驯化|权力(?:的确认|压迫)|尊师重道|不下席|敬酒KPI|谢师宴|课题组.*敬酒|导师.*劝酒|领导.*劝酒|平摊酒钱|平摊.*酒水)", re.I)),
        (3.0, re.compile(r"(敬酒|劝酒|挡酒|拒酒|逃酒|陪酒|祝酒词|敬酒词|端茶倒水|应酬|饭局|酒局|老登|职场.*酒|国企|央企|体制内|面子局|面子)", re.I)),
        (3.2, re.compile(r"\b(obedience|hierarchy|coerci|boss.*drink|corporate drinking|workplace drinking|forced to toast|mandatory drink)\b", re.I)),
    ],
    "T03_Peer_Party_KTV_Conformity": [
        (4.0, re.compile(r"(KTV|ktv|蹦迪|夜店|酒吧|清吧|酒桌游戏|真心话大冒险|摇骰子|同学聚会|朋友聚会|聚餐喝酒|散伙饭|毕业聚会|姐妹聚会|闺蜜聚会|约酒局|酒搭子|气氛组)", re.I)),
        (2.5, re.compile(r"(合群|不合群|随大流|哥们|室友|同学|朋友之间|拉帮结派|社交|破冰|凑局|带坏|交友)", re.I)),
        (4.5, re.compile(r"\b(peer pressure|peer-pressured|peer pressured|social pressure|social drinking|socially drinking|party hard|college part(?:y|ies)|high ?school part(?:y|ies)|house part(?:y|ies)|frat|keg|sleepover)\b", re.I)),
        (2.5, re.compile(r"\b(part(?:y|ies)|friends|friend group|bar|bars|club|clubs|pub|pubs|socializ|fit in|hang out|hanging out|drinking games|pong)\b", re.I)),
    ],
    "T04_LowABV_Sweet_Tipsy_Lifestyle": [
        (4.5, re.compile(r"(微醺|果酒|小甜酒|小甜水|低度酒|低度果酒|预调酒|预调鸡尾酒|便利店调酒|居家调酒|家庭调酒|自制鸡尾酒|调酒配方|调酒公式|早[cC]晚[aA]|早咖晚酒|日咖夜酒)", re.I)),
        (3.5, re.compile(r"(锐澳|RIO|强爽|梅见|青梅酒|梅子酒|柚子酒|荔枝酒|蜜桃酒|桃子酒|草莓酒|山楂酒|气泡酒|起泡酒|莫斯卡托|甜白|果立方|和乐怡|冰酒|米酒|清甜|果味|像果汁|像饮料|好入口|不上头|颜值高|拍照出片)", re.I)),
        (2.5, re.compile(r"(鸡尾酒|金汤力|莫吉托|Mojito|Highball|嗨棒|苏打水|水溶C|养乐多|冰杯|便利店.*100毫升|小二两|小瓶装|独酌|小酌|晚安酒|口粮酒|盒马|711|donki)", re.I)),
        # Removed bare 'truly' to avoid matching adverb "truly"!
        (4.5, re.compile(r"\b(hard seltzers?|white claws?|truly (?:hard )?seltzer|alcopop|four loko|smirnoff ice|tipsy|sweet drinks?|fruity drinks?|cocktails?|wine coolers?|mikes hard|mike's hard|craft beer)\b", re.I)),
    ],
    "T05_Academic_Cognitive_SelfMedication": [
        (4.8, re.compile(r"(微醺学习|强爽学习法|喝酒.*学习效果|边喝边看书|边喝酒边背|喝酒.*高考|高考.*喝酒|考研.*喝酒|期末.*喝酒|课堂上喝酒|考雅思.*喝|在学校偷偷喝酒|上课喝一口|考试喝一口|宿舍.*喝酒|寝室.*喝酒)", re.I)),
        (3.2, re.compile(r"(高考|高三|考研|考公|期末考|期末周|学业压力|学习压力|学习成绩|成绩下滑|背书|刷题|自习|补课|班主任|医学生|博士生|科研压力|宿管|ADHD|adhd|多动症|注意力分散|拖延症|专注力|心流)", re.I)),
        # Removed generic college/university/freshman/dorm/campus so party/peer posts stay in T03!
        (4.2, re.compile(r"\b(exams?|midterms?|finals|homework|studying|study(?:ing)?|grades|gpa|adhd|academic|school stress|college stress|into class|classroom|skipping class|failing class|flunked|assignments?|procrastinat|focus on school)\b", re.I)),
        (3.2, re.compile(r"\b(adhd|dopamine|executive dysfunction)\b", re.I)),
    ],
    "T06_Emotional_Escapism_Coping": [
        (4.5, re.compile(r"(借酒消愁|缓解压力|释放压力|喝酒解压|喝酒.*放松|缓解焦虑|缓解抑郁|抗忧郁|治疗抑郁|麻醉自己|麻痹|逃避现实|酒精助眠|喝点酒助眠|失眠.*喝|睡前.*喝|心情崩溃.*喝|失恋.*喝|生了大气.*散心)", re.I)),
        (3.0, re.compile(r"(解压|压力大|压力过大|焦虑|抑郁|忧郁|痛苦|难过|崩溃|委屈|孤独|空虚|内耗|精神内耗|高敏感|烦躁|失眠|睡不着|创伤|发泄情绪|情绪价值|买醉|喝闷酒|发疯|疗愈|慰藉|治愈|忘掉痛苦)", re.I)),
        (4.5, re.compile(r"\b(escapism|cope|coping|self-medicat|numb|numbing|wind down|unwind|decompress|relieve stress|stress relief|alleviate|drown my sorrows|forget my problems|cure his awkwardness|lower my.*anxiety|for my mental health)\b", re.I)),
        (3.2, re.compile(r"\b(stress|stressed|stressful|anxiety|anxious|depress|depression|lonely|loneliness|sad|unbearably sad|trauma|heartbreak|mental health|insomnia|emotions?|emotional|overwhelmed|miserable|pain)\b", re.I)),
    ],
    "T07_Early_Onset_Dependence_Trajectory": [
        (4.5, re.compile(r"(酒精上瘾|喝酒上瘾|酒精依赖|酒瘾|酗酒|戒酒|戒断|成瘾|上瘾行为|戒掉了|开始戒酒|每天.*喝|天天喝|离不开酒|第一次喝酒|多大第一次喝酒|什么时候开始.*喝酒|学会了喝酒)", re.I)),
        (2.5, re.compile(r"(自制力|控制不住|越喝越多|耐受|依赖|习惯性|酒鬼|酒蒙子)", re.I)),
        (4.8, re.compile(r"\b(iwndwyt|daily check-in|not drinking today|will not drink|sober|sobriety|sobernauts|alcoholism|(?<!non\s)(?<!non-)alcoholic|addiction|addicted|addict|relapse|relapsed|cravings?|withdrawals?|abstinence|recovery|recovering|day 1|days sober|months sober|year sober|years sober|quit drinking|stop drinking|stopped drinking|stopping)\b", re.I)),
        (3.5, re.compile(r"\b(first started drinking|how old were you|first drink|habitual|high functioning|progressive disease|hooked|dependency|dependent|drinking problem|problem with alcohol|aa meeting|rehab)\b", re.I)),
    ],
    "T08_Acute_Harm_Safety_Consequences": [
        (4.8, re.compile(r"(酒精中毒|酒驾|醉驾|断片|喝醉时做过|耍酒疯|喝吐|吐了|吐得|宿醉|宿醉脑雾|吐得昏天黑地|喝倒|喝大|烂醉如泥|出洋相|社死|打架|闹事|暴力|捡尸|占便宜|被性侵|酿悲剧|失去反抗|昏迷|呼吸异常|意识混乱)", re.I)),
        (2.8, re.compile(r"(喝醉|醉酒|发酒疯|失态|失控|冲动行为|意外事故|出事|头疼|头痛|头晕|晕乎|反胃|难受|胃疼|后悔死|被抓|处分|报警|吊水|住院|危险信号|注意安全)", re.I)),
        (4.8, re.compile(r"\b(drunk driving|drink driving|dui|dwi|alcohol poisoning|blackout|blacked out|blacking out|passed out|hangover|hungover|puke|puking|vomit|vomiting|throwing up|slurring|wasted|shitfaced|hammered|binge drinking|ambulance|hit (?:his|her|their) head|concussion|spiked|roofied?|gbl|ghb|date rape)\b", re.I)),
        (3.2, re.compile(r"\b(impaired decision|bad decisions|ruined.*holiday|ruined.*dinner|got caught|getting caught|scolding|grounded|safety|unattended|sexual assault|fight|fighting|accident|crash|hospital|er|seizures?|embarrass|regret|lied about it)\b", re.I)),
    ],
    "T09_Chronic_Neuro_Health_Risk": [
        (5.0, re.compile(r"(大脑发育|脑神经|前额叶|海马体|智商|变笨|变傻|脑萎缩|痴呆|阿尔茨海默|大脑衰老|大脑缩小|大脑杀手|发育中的大脑|发育轨迹|记忆力减退|认知风险|认知功能|神经科学)", re.I)),
        (4.5, re.compile(r"(伤脑|伤肝|肝损伤|肝癌|脂肪肝|肝硬化|肝功能|一[类级]致癌物|致癌|食管癌|乳腺癌|结直肠癌|ALDH2|乙醛|安全剂量为零|安全线为0|一滴酒都不能|胃黏膜|生殖系统|性早熟|智力发育迟缓|器官损伤|REM睡眠|睡眠结构)", re.I)),
        (3.0, re.compile(r"(危害|伤害身体|伤身体|伤身|健康风险|影响发育|身体发育|脑子|大脑|肝脏|心脏|肠胃|免疫力|致死|慢性病|有毒|毒素|代谢|精神问题|精神疾病|不可逆)", re.I)),
        (5.0, re.compile(r"\b(brain is still developing|brains? (?:aren't|are not|isn't|is not) fully developed|developing brain|brain development|brain damage|effects to the brain|prefrontal cortex|hippocampus|neurodevelopment|cognitive|iq|dementia|carcinogen|liver cancer|liver damage|cirrhosis|pancreatitis|organ damage|long-term health|health risk|alcohol deaths)\b", re.I)),
        (3.0, re.compile(r"\b(brain|liver|kidneys?|cancer|poison|toxic|depressant|chronic|health|medical reasons?|diabetes|cells?|heart|stomach|organism will be hurt|harmful)\b", re.I)),
    ],
    "T10_Law_Enforcement_Policy_Gap": [
        (5.0, re.compile(r"(未成年人保护法|预防未成年人犯罪法|禁酒令|美国电影.*绝对禁止|中国.*未成年人喝酒没人管|出售烟酒|卖酒给未成年|向未成年人售酒|核验身份证|查身份证|法律责任|谁来担|违法\+?伤害|犯法|违规行为|普法|ATF|21岁|18岁)", re.I)),
        (3.2, re.compile(r"(没人管|不管|监管|执法|法律|法规|禁止|合法|非法|未满18|未满21|法定饮酒年龄|小卖部|超市卖酒|有钱就能搞到酒|偷偷买酒|弄到酒)", re.I)),
        (5.0, re.compile(r"\b(legal drinking age|underage|illegal|fake id|arrested|police|cops|blue laws|get alcohol underage|methods to get alcohol|sneak alcohol|sneaking alcohol|steal.*alcohol|stealing.*alcohol|age limit|buy alcohol|buying alcohol|id check|carded)\b", re.I)),
        (3.2, re.compile(r"\b(law|laws|legal|europe|european|america|american|us|uk|germany|ireland|country|countries|21|18|16|store|shop|liquor store|permitted|allowed|strict|taboo|enforcement)\b", re.I)),
    ],
    "T11_Mocktail_Sober_Substitution": [
        # Removed bare 饮料|果汁|茶饮 to eliminate false positives on cocktail recipes / "含酒精饮料"!
        (5.2, re.compile(r"(无醇|以茶代酒|以水代酒|代替酒|替代饮品|替代方案|替代品|大麦茶|菊花茶|无糖酸奶|玉米汁|气泡水代替|喝白开水代替|喝茶代替|用茶代替|无酒精|0度啤酒|零度啤酒|运动解压|跑步解压|健康替代|口香糖.*替代|茶桌)", re.I)),
        (2.5, re.compile(r"(不碰酒.*(?:喝茶|饮料)|滴酒不沾.*(?:茶|饮料)|不喝.*喝茶|换成茶|以饮料代酒)", re.I)),
        (5.2, re.compile(r"\b(na beer|na drinks?|na beverages?|non-alcoholic|non alcoholic|mocktails?|virgin drinks?|0\.0%|zero proof|hop water|athletic brewing|flavored seltzers?|seltzer water|sparkling water|soda water|la ?croix|bubly|kombucha|ginger ale|apple juice|soda pop|craft soda|slushee|replacing.*beer|replace.*alcohol|stand-ins|byob|bring your own)\b", re.I)),
        (2.8, re.compile(r"\b(soda|pop|(?<!do the )(?<!doing )(?<!snort )(?<!snorting )coke|sprite|diet coke|club soda|tonic|mock|substitute|alternative|clear american|vernors|canada dry|o'douls|odouls)\b", re.I)),
    ],
    "T12_Rebellion_Identity_Coolness": [
        # Removed bare 面子 so Q3/Q4 face-coercion stays cleanly in T02!
        (4.5, re.compile(r"(耍酷|装酷|装成熟|装B|装逼|叛逆|对抗成年人的规训|成年人的规训|大人模样|成人礼|长成大人|炫耀|虚荣|标榜自己|古惑仔|不良少年|混混|社会青年|抽烟喝酒作风|显得自己很厉害|证明自己长大|早熟)", re.I)),
        (2.6, re.compile(r"(酷|炫|成熟|长大|叛逆期|青春期|好奇心|模仿|效仿|跟风|幼稚|堕落|虚荣心|逼格|有范)", re.I)),
        (4.8, re.compile(r"\b(rebellious|rebellion|rebel|romanticis|romanticiz|glorif|look cool|trying to be cool|think it's cool|being cool|edgy|act adult|feel grown|grown up|mature|badass|attention seekers?|stereotype|(?<!out of )curiosity|curious|forbidden fruit|taboo)\b", re.I)),
        (2.5, re.compile(r"\b(cool|dumb|stupid|idiots?|moron|immature|rebellious things|skipping class|vandalism|trespassing|sneaking out|curfew|prove|identity|status|image)\b", re.I)),
    ],
}

QUERY_FALLBACK_THEME = {
    ("zh", "Q1"): "T12_Rebellion_Identity_Coolness",
    ("zh", "Q2"): "T01_Family_Festival_Initiation",
    ("zh", "Q3"): "T02_Anti_Jiuzhuo_Obedience_Rejection",
    ("zh", "Q4"): "T03_Peer_Party_KTV_Conformity",
    ("zh", "Q5"): "T04_LowABV_Sweet_Tipsy_Lifestyle",
    ("zh", "Q6"): "T06_Emotional_Escapism_Coping",
    ("zh", "Q7"): "T09_Chronic_Neuro_Health_Risk",
    ("en", "Q1"): "T07_Early_Onset_Dependence_Trajectory",
    ("en", "Q2"): "T01_Family_Festival_Initiation",
    ("en", "Q3"): "T03_Peer_Party_KTV_Conformity",
    ("en", "Q4"): "T03_Peer_Party_KTV_Conformity",
    ("en", "Q5"): "T10_Law_Enforcement_Policy_Gap",
    ("en", "Q6"): "T07_Early_Onset_Dependence_Trajectory",
    ("en", "Q7"): "T09_Chronic_Neuro_Health_Risk",
}


_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def score_themes(row: dict, content_type: str) -> Tuple[str, str, str]:
    if content_type == "off_topic_noise":
        return "off_topic", "none", "off_topic:0.0"

    title = row["title_clean"]
    text = row["text_clean"]
    lang = row["language"]
    plat = row["platform"]
    q = row["query_cluster"]
    is_sc = row["is_search_card"].lower() == "true"

    title_mult = 0.18 if is_sc else 0.65

    scores: Dict[str, float] = {t: 0.0 for t in THEMES}
    for theme, rules in THEME_LEXICONS.items():
        s = 0.0
        for weight, pat in rules:
            # Prevent Chinese brand/slang patterns (e.g., RIO inside 'serious'/'curious') from firing on EN text
            if lang == "en" and _HAS_CJK_RE.search(pat.pattern):
                continue
            text_hits = min(len(pat.findall(text)), 4)
            title_hits = min(len(pat.findall(title)), 2)
            if text_hits:
                s += weight * (1.0 + 0.35 * (text_hits - 1))
            if title_hits:
                s += weight * title_mult * (1.0 + 0.25 * (title_hits - 1))
        scores[theme] = round(s, 2)

    # Contextual disambiguation grounded in verified thread/platform semantics
    if lang == "en":
        # Demote bare country mentions in T10 when no explicit legal/age/retail word is present
        if scores["T10_Law_Enforcement_Policy_Gap"] > 0 and not re.search(
            r"\b(law|laws|legal|illegal|underage|fake id|arrested|police|cops|age limit|21|18|16|liquor store|carded|id check|permitted|allowed|enforcement|sneak|steal|buy alcohol|buying alcohol)\b",
            title + " " + text,
            re.I,
        ):
            scores["T10_Law_Enforcement_Policy_Gap"] = round(max(0.0, scores["T10_Law_Enforcement_Policy_Gap"] - 1.5), 2)
        if plat == "Reddit (r/stopdrinking)":
            if "The Daily Check-In" in title:
                scores["T07_Early_Onset_Dependence_Trajectory"] += 2.2
            elif "Holiday Sobervival" in title:
                scores["T01_Family_Festival_Initiation"] += 2.2
                scores["T07_Early_Onset_Dependence_Trajectory"] += 1.5
            elif "SO. MUCH. POP!" in title:
                scores["T11_Mocktail_Sober_Substitution"] += 4.5
            elif "Non-Alcoholic Drinks That Taste Like Hard Seltzers" in title:
                scores["T11_Mocktail_Sober_Substitution"] += 4.5
            elif "Flavored seltzer and the alcohol mind-warp" in title:
                scores["T11_Mocktail_Sober_Substitution"] += 4.5
            elif "Alternatives to Truly Unruly?" in title or "fruity-flavored sparkling seltzer water" in title:
                scores["T11_Mocktail_Sober_Substitution"] += 4.8
                scores["T04_LowABV_Sweet_Tipsy_Lifestyle"] = max(0.0, scores["T04_LowABV_Sweet_Tipsy_Lifestyle"] - 2.0)
            elif 'I hate that Hard Seltzer is what is "In" now.' in title:
                scores["T04_LowABV_Sweet_Tipsy_Lifestyle"] += 4.0
            elif "Anyone else find alcohol was the cause of mental health issues" in title or "Anyone with preexisting mental health issues" in title:
                scores["T06_Emotional_Escapism_Coping"] += 4.5
            elif "impact of binge drinking when I started drinking in college" in title:
                scores["T08_Acute_Harm_Safety_Consequences"] += 2.5
                scores["T09_Chronic_Neuro_Health_Risk"] += 1.5
            elif title == "Teens these days....":
                scores["T01_Family_Festival_Initiation"] += 3.2
                scores["T03_Peer_Party_KTV_Conformity"] += 1.2
                if re.search(r"\b(bubbly water|sparkling|seltzer|na |non-alcoholic)\b", text, re.I):
                    scores["T11_Mocktail_Sober_Substitution"] += 2.5
            elif "Habitual Evening Drinks" in title or "Hard to commuting to sobriety" in title or "23, sober for 397 days" in title or "Bought a case of hard seltzer" in title:
                scores["T07_Early_Onset_Dependence_Trajectory"] += 3.5
                if "Bought a case of hard seltzer" in title:
                    scores["T04_LowABV_Sweet_Tipsy_Lifestyle"] = max(0.0, scores["T04_LowABV_Sweet_Tipsy_Lifestyle"] - 3.0)
            elif "Overhead My Teen Daughter" in title or "My teenage son noticed" in title:
                scores["T01_Family_Festival_Initiation"] += 3.0
            elif any(
                k in title
                for k in (
                    "Ruined another holiday",
                    "Family dinner went horribly wrong",
                    "avoid family holiday parties",
                    "My own parents offered me a drink",
                    "family's drinking wasn't normal",
                )
            ):
                scores["T01_Family_Festival_Initiation"] += 2.5
            elif "How old were you when you first started drinking?" in title:
                scores["T07_Early_Onset_Dependence_Trajectory"] += 3.5
        elif plat == "Reddit (r/Parenting)":
            if "17 y/o Tried alcohol at a party" in title:
                scores["T01_Family_Festival_Initiation"] += 1.5
                scores["T03_Peer_Party_KTV_Conformity"] += 1.2
            elif "My son (24)" in title:
                scores["T01_Family_Festival_Initiation"] += 2.0
                scores["T08_Acute_Harm_Safety_Consequences"] += 1.5
            elif "Partner inviting coworker" in title:
                scores["T01_Family_Festival_Initiation"] += 2.2
        elif plat == "Reddit (r/teenagers)":
            if any(
                k in title.lower()
                for k in (
                    "parents said i could start drinking",
                    "drank infront of my parents",
                    "parents let you drink",
                    "parents won't let me drink",
                    "parents won’t let me drink",
                    "parents are letting me drink",
                    "parents think i",
                    "cool family that let's me drink",
                    "drink at kids events",
                    "underage drinking with a parent",
                    "parents left the house",
                    "parents tolerate you drinking",
                    "shoutout to my dad who is out drinking",
                    "parents took all my booze",
                    "parents let y'all drink",
                    "parents offer me alcohol",
                    "parents allow you to get drunk",
                    "big part of the family to bond",
                    "parents said i could drink",
                    "parents to let me drink",
                )
            ):
                scores["T01_Family_Festival_Initiation"] += 3.2
            elif "Stop romanticising underage drinking" in title:
                scores["T12_Rebellion_Identity_Coolness"] += 2.5
            elif "brain is still developing" in title:
                if scores["T08_Acute_Harm_Safety_Consequences"] < 4.5 and scores["T10_Law_Enforcement_Policy_Gap"] < 4.5:
                    scores["T09_Chronic_Neuro_Health_Risk"] += 2.0
            elif "Help underage drinking problems" in title or "Partied a little too hard" in title or "drinking alone with my manager" in title:
                scores["T08_Acute_Harm_Safety_Consequences"] += 3.5
            elif "not being able to check out alcohol at work" in title:
                scores["T10_Law_Enforcement_Policy_Gap"] += 4.0
            elif "I have Officially been sober for 1 whole year!" in title:
                scores["T07_Early_Onset_Dependence_Trajectory"] += 3.5
            elif any(
                k in title
                for k in (
                    "Throughout my entire high school career",
                    "Anyone else just refuse to go to parties",
                    "What to expect from a high school party",
                    "Do a lot of people in your high school drink",
                    "first party with alcohol",
                    "Going to my first high school party",
                    "pressured to do so by friends",
                    "amount of peer pressure there is for people to drink",
                )
            ):
                scores["T03_Peer_Party_KTV_Conformity"] += 2.5
        elif plat == "Reddit (r/AskReddit)":
            if "What did your parents do" in title or "kids parents are fine with it" in title or "dad wants one of my kidneys" in title:
                scores["T01_Family_Festival_Initiation"] += 2.5
            elif "avoid partying" in title or "stay social with your drinking buddies" in title:
                scores["T03_Peer_Party_KTV_Conformity"] += 2.0
    else:
        if content_type == "commercial_soft_ad" and q == "Q5":
            scores["T04_LowABV_Sweet_Tipsy_Lifestyle"] += 3.5
        if title == "少喝点也不行：孩子饮酒的后果比大人严重得多":
            scores["T09_Chronic_Neuro_Health_Risk"] += 6.0
        elif title == "为什么中国某些未成年人喝酒没人管，而美国电影未成年人绝对禁止喝酒？":
            scores["T10_Law_Enforcement_Policy_Gap"] += 3.0
        elif title == "如何看待4名高中生在课堂上喝酒吃肉的事？":
            scores["T05_Academic_Cognitive_SelfMedication"] += 1.5
            scores["T12_Rebellion_Identity_Coolness"] += 1.5
        elif title == "那些便利店里100毫升装的烈酒都是卖给谁的？":
            scores["T04_LowABV_Sweet_Tipsy_Lifestyle"] += 1.8
        elif title == "你喝醉时做过什么事？":
            scores["T08_Acute_Harm_Safety_Consequences"] += 3.0
        elif title in ("大家好，我想问的是：男生你们多大第一次喝酒？", "第一次喝酒的人都有什么体验？"):
            scores["T07_Early_Onset_Dependence_Trajectory"] += 2.5
        elif any(k in title for k in ("酒桌文化", "敬酒", "不喝酒就是看不起我", "不喝就是不给面子", "劝酒", "平摊酒钱")):
            if q in {"Q3", "Q4"}:
                scores["T02_Anti_Jiuzhuo_Obedience_Rejection"] += 2.8
            elif q == "Q2":
                scores["T01_Family_Festival_Initiation"] += 2.0
                scores["T02_Anti_Jiuzhuo_Obedience_Rejection"] += 1.5

    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    top1_name, top1_val = ranked[0]
    top2_name, top2_val = ranked[1]

    if top1_val <= 0.0:
        primary = QUERY_FALLBACK_THEME.get((lang, q), "T07_Early_Onset_Dependence_Trajectory")
        scores[primary] = 0.35
        top1_name, top1_val = primary, 0.35
    else:
        primary = top1_name

    secondaries = [
        name
        for name, val in ranked[1:5]
        if val >= 3.0 and val >= 0.45 * top1_val
    ][:3]

    secondary_str = "|".join(secondaries) if secondaries else "none"
    top2_str = f"{top1_name}:{top1_val:.1f}|{top2_name}:{top2_val:.1f}"
    return primary, secondary_str, top2_str


# =============================================================================
# 5. LAYER 2: AGE FOCUS (QA-REFINED — FIXED 女孩子/男孩子 BUG)
# =============================================================================

ZH_PARENT_INTERGEN_RE = re.compile(
    r"(家长|爸妈|父母|爸爸|妈妈|老爸|老妈|亲戚|长辈|爷爷|奶奶|外公|外婆|公公|叔叔|舅舅|"
    r"小孩|小朋友|(?<![男女小坏好熊])孩子(?!气)|未满12岁|儿童|三岁|十岁|小辈|家庭聚会|年夜饭|走亲戚|给.*孩子.*喝|喂酒|逗孩子)",
    re.I,
)
ZH_DISCLAIMER_STRIP_RE = re.compile(
    r"(#?未成年人?(?:不得|请勿|禁止)饮酒|#?请勿过量饮酒|理性适度饮酒|好酒莫贪杯)"
)
ZH_ADOLESCENT_RE = re.compile(
    r"(高中生|初中生|中学生|高一|高二|高三|初一|初二|初三|高中学|普高|中招|高考|"
    r"未成年|青少年|青春期|少年|1[2-7]岁|十五岁|十六岁|十七岁|十四岁|十二岁|十三岁|班主任|课堂上喝酒|校服|晚自习)",
    re.I,
)
ZH_COLLEGE_YA_RE = re.compile(
    r"(大学生|研究生|研一|研二|博士生|导师|师门|课题组|谢师宴|本科|大一|大二|大三|大四|"
    r"大学毕业|毕业季|宿舍|寝室|宿管|舍友|室友|考研|考公|雅思|医学生|实习生|校招|00后|95后|20岁|刚入社会|年轻人)",
    re.I,
)

EN_PARENT_INTERGEN_RE = re.compile(
    r"\b(my parents|own parents|our parents|mom|dad|mother|father|stepmother|in-laws|"
    r"my son|my daughter|our son|our daughter|our child|our kid|teen daughter|teenage son|tween|"
    r"family dinner|family holiday|family's drinking|parenting|raise a kid|my kid|my kids|children|"
    r"parents offered|parents let|parents said|infront of my parents|scolding from your parents)\b",
    re.I,
)
EN_ADOLESCENT_RE = re.compile(
    r"\b(teen|teens|teenager|teenagers|teenage|high ?school|high ?schoolers?|middle ?school|"
    r"underage|minor|minors|adolescen|youth|7th grade|8th grade|9th grade|10th grade|11th grade|12th grade|"
    r"1[2-7]\s*(?:y/?o|yr|year|years)|im 1[3-7]|i'm 1[3-7]|age 1[2-7]|at 1[3-7]|sleepover|into class)\b",
    re.I,
)
EN_COLLEGE_YA_RE = re.compile(
    r"\b(college|university|freshman|sophomore|junior|senior|dorm|campus|frat|sorority|"
    r"graduat|2[0-5]\s*(?:y/?o|yr|year|years)|23,\s*sober|24\)|25 year old|early 20s|twenties|young adult)\b",
    re.I,
)


def classify_age_focus(row: dict, content_type: str, primary_theme: str) -> str:
    if content_type == "off_topic_noise":
        return "na"

    lang = row["language"]
    plat = row["platform"]
    title = row["title_clean"]
    text = row["text_clean"]
    q = row["query_cluster"]
    is_sc = row["is_search_card"].lower() == "true"

    eval_text = text if is_sc else f"{title}\n{text}"

    if lang == "en":
        if plat == "Reddit (r/Parenting)":
            return "parental_intergenerational"
        if plat == "Reddit (r/stopdrinking)":
            if any(
                k in title
                for k in (
                    "Overhead My Teen Daughter",
                    "My teenage son noticed",
                    "Teens these days....",
                    "family's drinking wasn't normal",
                    "My own parents offered",
                    "Family dinner went horribly wrong",
                    "avoid family holiday parties",
                    "Ruined another holiday",
                    "1 small glass of wine with family",
                )
            ):
                return "parental_intergenerational"
            if "impact of binge drinking when I started drinking in college" in title:
                return "college_young_adult"
            if "23, sober" in title or EN_COLLEGE_YA_RE.search(eval_text):
                if not EN_PARENT_INTERGEN_RE.search(eval_text):
                    return "college_young_adult"
            if "How old were you when you first started drinking?" in title and EN_ADOLESCENT_RE.search(text):
                return "adolescent_direct"
            if EN_PARENT_INTERGEN_RE.search(text) and primary_theme == "T01_Family_Festival_Initiation":
                return "parental_intergenerational"
            return "general_adult_or_cultural"

        if plat == "Reddit (r/teenagers)":
            if any(
                k in title.lower()
                for k in (
                    "my parents said i could start drinking",
                    "drank infront of my parents",
                    "do your parents let you drink",
                    "my parents won't let me drink",
                    "my parents won’t let me drink",
                    "my parents are letting me drink",
                    "parents think i",
                    "cool family that let's me drink",
                    "drink at kids events",
                    "underage drinking with a parent",
                    "parents left the house",
                    "parents tolerate you drinking",
                    "shoutout to my dad who is out drinking",
                    "parents took all my booze",
                    "parents let y'all drink",
                    "parents offer me alcohol",
                    "parents allow you to get drunk",
                    "big part of the family to bond",
                    "parents said i could drink",
                    "parents to let me drink",
                )
            ):
                return "parental_intergenerational"
            return "adolescent_direct"

        if any(k in title for k in ("underage/teenage drinking", "highschool party", "avoid partying")):
            return "adolescent_direct"
        if any(k in title for k in ("What did your parents do", "kids parents are fine with it", "dad wants one of my kidneys")):
            return "parental_intergenerational"
        if any(k in title for k in ("freshman year in college", "25 year old college graduate", "College graduates/students", "parties at university")):
            return "college_young_adult"
        if EN_ADOLESCENT_RE.search(eval_text):
            return "adolescent_direct"
        if EN_COLLEGE_YA_RE.search(eval_text):
            return "college_young_adult"
        if EN_PARENT_INTERGEN_RE.search(eval_text):
            return "parental_intergenerational"
        return "general_adult_or_cultural"

    # Chinese age_focus (strip boilerplate "#未成年人不得饮酒" disclaimers before scoring!)
    eval_clean = ZH_DISCLAIMER_STRIP_RE.sub("", eval_text)
    p_hits = len(ZH_PARENT_INTERGEN_RE.findall(eval_clean))
    a_hits = len(ZH_ADOLESCENT_RE.findall(eval_clean))
    c_hits = len(ZH_COLLEGE_YA_RE.findall(eval_clean))

    if not is_sc:
        if any(
            k in title
            for k in (
                "家长总喜欢让自己的孩子给长辈",
                "未满12岁的孩子喝酒",
                "给我的小孩喂酒",
                "家长总爱让孩子添酒倒水",
                "爸爸喝醉酒",
                "和爸妈一起喝",
                "亲戚逗孩子抿一口酒",
                "为什么小朋友绝对不能喝酒",
                "过年酒场多",
                "爸爸想让我用啤酒去祝贺外公",
                "春节走亲戚",
                "长辈劝小辈",
                "全家大聚会",
                "劝未成年喝酒不是爱",
                "儿童时期的一次过量饮酒",
                "十岁左右喝了两斤",
                "大人不给小孩子喝酒",
                "孩子饮酒的后果",
            )
        ):
            return "parental_intergenerational"
        if any(
            k in title
            for k in (
                "高中生", "初中生", "中学生", "高三", "高二", "高一",
                "未成年", "青少年", "十五岁", "17岁", "12岁", "高考",
            )
        ):
            if q == "Q2" and p_hits >= 2:
                return "parental_intergenerational"
            return "adolescent_direct"
        if any(
            k in title
            for k in (
                "大学生", "研究生", "研一", "谢师宴", "师门", "课题组",
                "宿舍", "考研", "博士生", "医学生", "00后", "07年女大", "20岁", "毕业季",
            )
        ):
            return "college_young_adult"
        # General adult medical explainers shouldn't get flipped to parental on 1 casual mention
        if content_type == "clinical_edu_popsci" and a_hits == 0 and p_hits <= 1:
            return "general_adult_or_cultural"

    if q == "Q2" and (p_hits >= 1 or primary_theme == "T01_Family_Festival_Initiation"):
        return "parental_intergenerational"
    if a_hits >= 2 and a_hits >= p_hits:
        return "adolescent_direct"
    if p_hits >= 2 and p_hits > a_hits:
        return "parental_intergenerational"
    if a_hits >= 1 and c_hits == 0 and p_hits == 0:
        return "adolescent_direct"
    if c_hits >= 2 or (c_hits >= 1 and re.search(r"(大学生|研究生|宿舍|寝室|大学|00后|考研|毕业|实习|学生党|大一|大二|大三|大四|社团)", eval_text)):
        return "college_young_adult"
    if p_hits >= 1 and content_type != "clinical_edu_popsci":
        return "parental_intergenerational"
    if is_sc and q in {"Q1", "Q7"} and re.search(r"(学生|学校|老师|班上|家长|发育|小孩|(?<![男女小])孩子)", text):
        return "adolescent_direct"
    if is_sc and q == "Q5" and re.search(r"(学生党|寝室|宿舍|同学聚会|年轻人)", text):
        return "college_young_adult"
    return "general_adult_or_cultural"


# =============================================================================
# 6. LAYER 5: RISK AWARENESS (QA-REFINED)
# =============================================================================

ZH_ACUTE_RISK_RE = re.compile(
    r"(酒精中毒|酒驾|醉驾|断片|耍酒疯|喝吐|吐了|吐得|吐到|呕吐|宿醉|脑雾|喝倒|喝趴|喝大|烂醉|"
    r"失态|失控|发酒疯|打架|斗殴|暴力|出事|事故|意外事故|出意外|发生意外|摔伤|摔倒|车祸|被捡尸|占便宜|被性侵|失去反抗|"
    r"昏迷|呼吸异常|洗胃|吊水|住院|急救|窒息|误吸|后悔|头疼|头痛|头晕|恶心|反胃|难受|"
    r"胃疼|胃难受|伤胃|误事|出洋相|社死|被抓|报警|处分|悲剧|危险|注意安全|出危险|后劲大|易醉|上头|"
    r"意识混乱|不可挽回的损失|差点.*碾过|差点毁了)",
    re.I,
)

ZH_CHRONIC_RISK_RE = re.compile(
    r"(大脑发育|伤脑|伤到大脑|损害大脑|损伤大脑|大脑损伤|大脑萎缩|脑萎缩|大脑缩小|大脑衰老|脑神经|前额叶|海马体|"
    r"对大脑的影响|大脑功能|神经系统.*损害|中枢神经系统.*(?:不成熟|损害)|神经发育受阻|白质的完整性|"
    r"智商|变笨|变傻|痴呆|阿尔茨海默|记忆力(?:减退|下降|破坏|影响)|破坏记忆力|认知(?:风险|功能|损伤|能力)|"
    r"伤肝|肝损伤|肝功能|肝细胞|肝癌|脂肪肝|肝硬化|致癌|致癌物|一[类级]致癌|癌(?:症|风险)|食管癌|乳腺癌|"
    r"胃黏膜|胃溃疡|胰腺|心血管|血压|肾|器官|伤害身体|伤身体|(?<!大酌)伤身|健康(?:危害|风险)|"
    r"智力发育|发育迟缓|发育完善|影响发育|身体发育|性早熟|生殖系统|免疫力|慢性病|代谢|"
    r"ALDH2|乙醛|安全剂量为零|安全线为0|一滴酒都不能|REM睡眠|睡眠结构|神经递质|抑郁.*恶化|"
    r"酒精依赖|成瘾|上瘾|酒瘾|酗酒|戒断|精神问题|精神疾病|不可逆)",
    re.I,
)

ZH_ACUTE_NEGATE_RE = re.compile(r"(不上头|不会头疼|不头疼|不会头痛|不会难受|不醉人|不会醉|不至于烂醉|不大醉|不会喝到失态|没啥问题|没什么问题)")

EN_ACUTE_RISK_RE = re.compile(
    r"\b(drunk driving|drink driving|dui|dwi|driving drunk|driving while drunk|drive drunk|"
    r"alcohol poisoning|blackout|blacked out|blacking out|passed out|pass out|"
    r"hangover|hungover|puke|puked|puking|vomit|vomiting|throw up|throwing up|"
    r"slurring|stumbling|impaired decision|bad decisions|poor judgment|awful judgement|"
    r"fight|fighting|violence|assault|rape|roofied?|spiked?|gbl|ghb|date rape|unattended|unsafe|dangerous|accident|crash|"
    r"ambulance|emergency room|literally dying|hit (?:his|her|their) head|concussion|unconscious|"
    r"arrested|jail|cops|police|got caught|caught drinking|hospital|er|stomach pumped|seizures?|ruined|wrecked|shame|"
    r"regret|embarrass|lost control|out of control|sick|nausea|headache|drank too much|binge)\b",
    re.I,
)

EN_CHRONIC_RISK_RE = re.compile(
    r"\b(brain is still developing|brains? (?:aren't|are not|isn't|is not) fully developed|developing brain|brain development|brain damage|effects to the brain|brain is.{0,14}bad shape|prefrontal cortex|"
    r"hippocampus|neurodevelopment|memory|cognitive|iq|dementia|brain cells?|"
    r"liver|cirrhosis|liver cancer|liver failure|transplant|pancreatitis|kidneys?|heart|stomach|organ|organism will be hurt|"
    r"carcinogen|cancer|toxic|poison|chronic|long-term|health risk|harmful to.*body|(?:terrible|bad) for (?:your|their|our) health|diabetes|alcohol deaths|"
    r"alcoholism|(?<!non\s)(?<!non-)alcoholic|addiction|addicted|addict|dependency|dependent|hooked|withdrawals?|tolerance|barely functioning|"
    r"progressive disease|relapse|depressant|worsen.*depression|mental health|sleep quality|rem sleep|destroy.*life)\b",
    re.I,
)


def classify_risk_awareness(row: dict, content_type: str) -> str:
    if content_type == "off_topic_noise":
        return "na"

    lang = row["language"]
    text = row["text_clean"]

    if lang == "zh":
        cleaned = ZH_ACUTE_NEGATE_RE.sub("", text)
        if content_type == "commercial_soft_ad":
            cleaned = re.sub(r"(理性适度饮酒|未成年人?(?:不得|请勿|禁止)饮酒|微醉而不伤|相对不伤身|好酒莫贪杯)", "", cleaned)
        acute = bool(ZH_ACUTE_RISK_RE.search(cleaned))
        chronic = bool(ZH_CHRONIC_RISK_RE.search(cleaned))
        if chronic and re.search(r"(没什么关系|没啥问题|有个p影响|不会影响|智商不会下降|适当饮酒还是有好处|应该没什么大碍)", text) and not re.search(r"(但是|不过|过量|长期|酗酒|一直喝).{0,20}(伤|害|影响|萎缩|依赖)", text):
            chronic = False
    else:
        eval_text = text
        acute = bool(EN_ACUTE_RISK_RE.search(eval_text))
        chronic = bool(EN_CHRONIC_RISK_RE.search(eval_text))
        if acute and not re.search(
            r"\b(drunk driving|drink driving|dui|dwi|alcohol poisoning|blackout|blacked out|passed out|hangover|hungover|puke|vomit|throw up|impaired|bad decisions|awful judgement|fight|assault|roofied?|spiked|gbl|ghb|unattended|unsafe|dangerous|accident|crash|ambulance|hit (?:his|her|their) head|concussion|unconscious|arrested|got caught|caught drinking|hospital|seizures?|ruined|regret|lost control|drank too much|binge|shame|embarrass)\b",
            eval_text,
            re.I,
        ):
            if not re.search(r"\b(hangover|hungover|drunk|drinking|booze|alcohol|vomiting|puking|sick.*drinking|drinking.*sick)\b", eval_text, re.I):
                acute = False
        if chronic and re.search(r"\b(non[\s-]alcoholics?)\b", eval_text, re.I) and not re.search(
            r"\b(brain|liver|cancer|carcinogen|poison|toxic|addict|alcoholism|dependent|hooked|withdrawals?|relapse|depressant|chronic|organ|health)\b",
            re.sub(r"\bnon[\s-]alcoholics?\b", "", eval_text, flags=re.I),
            re.I,
        ):
            chronic = False

    if acute and chronic:
        return "both_acute_and_chronic"
    if acute:
        return "acute_behavioral_only"
    if chronic:
        return "chronic_neuro_organ_only"
    return "none"


# =============================================================================
# 7. LAYER 4: STANCE (QA-REFINED — CALIBRATED ZH STANCE RECALL)
# =============================================================================

ZH_STANCE_RULES = {
    "critical_anti_coercion": [
        (4.5, re.compile(r"(酒桌文化是糟粕|拒绝酒桌文化|讨厌酒桌文化|反感酒桌文化|酒桌文化请滚开|服从性测试|职场霸凌|道德绑架|劝酒绑架|用酒绑架|权力(?:的确认|压迫)|驯化手段|封建余毒|陈规陋习|令人作呕)", re.I)),
        (3.8, re.compile(r"(非常讨厌.{0,8}劝酒|恶心.{0,8}劝酒|最讨厌.{0,8}劝酒|劝酒特别狠|直接炸了|吼出来|凭什么.{0,8}(?:逼|给.*面子)|凭啥.{0,8}(?:逼|给.*面子)|你的面子.*没那么大|强迫.{0,8}喝|逼着.{0,8}(?:喝|敬酒)|平摊酒钱|没有敬酒陪酒的义务|不该平摊|不喝就不给面子.{0,14}(?:恶心|烦|滚|怼|傻逼|毛病|双标)|去他妈的|不要脸|老登|蠢到家|拦下来|直接翻脸|断绝往来|毫无用处的一套形式|心力憔悴|沦为筹码|这样的酒局.*能喜欢吗)", re.I)),
        (2.8, re.compile(r"(劝酒退|拒酒话术|挡酒|逃酒|明确拒绝|怼回去|不伺候|不想迎合|劝酒.*烦|反感劝酒|不喜欢酒桌|抵触|硬要我喝|逼我喝酒|疯狂劝酒|讨厌.*敬酒|反感.*敬酒|总被逼着|真无语|最烦.*劝酒|强行劝酒|不想敬|别逼|没必要硬逼|极度厌恶|真没意思)", re.I)),
    ],
    "harm_warning_recovery": [
        (4.5, re.compile(r"(安全剂量为零|安全线为0|一滴酒都不能|严禁未成年|绝对不能喝酒|未成年人禁止饮酒|明令禁止|不要喝酒|别喝酒|戒酒|把酒戒了|千万别喝|切勿饮酒|饮鸩止渴|危害很大|伤害很大|后果很严重|不可逆|致癌物|大脑杀手|早戒早好|再也不喝|最好不要沾|找罪受)", re.I)),
        (3.4, re.compile(r"(伤脑|伤肝|成瘾|上瘾|酒精依赖|酒精中毒|差点毁了|差点.*碾过|毁了|后悔|糟糕生活|劝你别喝|不建议喝酒|不建议未成年|警惕|敲响.*警钟|违法\+?伤害|有害无益|借酒消愁愁更愁|虚假的高效|偷走.*深度睡|一直喝会伤身体|直接劝阻|远离.*酒|憋喝酒|不是什么好东西|有害|自毁前程|坏习惯)", re.I)),
        (2.2, re.compile(r"(少喝点|尽量别喝|别碰酒|健康替代|不提倡|危害|伤身|不要沾|想想后果|不该喝|不能喝|别喝太多|劝.*戒|伤身体)", re.I)),
    ],
    "normalizing_pro": [
        (4.5, re.compile(r"(好喝到飞起|好喝到爆炸|好喝死了|强烈推荐|闭眼入|无限回购|长期复购|夯爆了|超好喝|简直太好喝|酒是个好东西|酒是最好的抗忧郁剂|真诚建议抑郁的人多喝酒|低成本治疗抑郁.*灌醉|好喜欢微醺|太爽了|巴适得很)", re.I)),
        (3.2, re.compile(r"(微醺(?:刚刚好|真舒服|太爽|快乐|的快乐|自由|体验)|收获.*快乐|值得尝一尝|推荐几款|很适合.*喝|配.*绝配|一口就爱上|没事就想喝|喝着像果汁|喝完.*解压|特别解压|喝点酒.*效率|进入心流|挺好喝|真的好喝|很喜欢喝|爱喝酒|开心|太精彩了)", re.I)),
        (2.4, re.compile(r"(适当饮酒还是有好处|喝一点没关系|喝点啤酒不是什么大问题|偶尔喝一点没什么|挺正常的|很正常|聚会就该这么玩|嗨起来|小酌怡情|享受微醺|解锁.*微醺|酒桌话术|万能敬酒公式|高情商敬酒|该学点酒桌文化|礼仪.*一定要知道|敬酒的目的在于|不觉得有错|没问题呀|喝点酒挺好)", re.I)),
    ],
    "ambivalent_pragmatic": [
        (3.8, re.compile(r"(微醺就好|适度饮酒|适量饮酒|把握好度|不要贪杯|别喝多|小酌怡情大酌伤身|体面挡掉|不伤和气|委婉地拒绝|不失礼貌|高情商.*回复|怎么劝合理|怎么处理|怎么回|该如何|纠结|一边.*一边|想喝又怕|不敢喝太多|虽然.*但还是想喝|可以喝但没必要|有节制)", re.I)),
        (2.6, re.compile(r"(看情况|分情况|适量|适度|克制|点到为止|因人而异|既要.*又要|利弊|双刃剑|不过.*别过量|可以喝一点但|偶尔.*没事但|能不能喝|正常吗|可以吗|有错吗|会影响.*吗|怎么办|求推荐|应付|搪塞|敷衍|理性喝酒|全看人|各有利弊)", re.I)),
    ],
    "neutral_informational": [
        (3.5, re.compile(r"(从心理学角度|从社会学|历史原因|文化差异|普法时间|全美50个州|美国烟，酒，枪支|参考化妆品销售|消费现象|通常有两层含义|本质上是|客观来说|数据表明|统计显示|机制|原因如下)", re.I)),
        (2.0, re.compile(r"(主要有以下几点|一方面.*另一方面|首先.*其次.*最后|一般来说|大体上|据统计|分析一下|个人观点)", re.I)),
    ],
}

EN_STANCE_RULES = {
    "harm_warning_recovery": [
        (4.8, re.compile(r"\b(iwndwyt|i will not drink|not drinking today|stay sober|staying sober|days sober|months sober|year sober|years sober|quit drinking|stop drinking|stopped drinking|sobriety|recovery|recovering|daily check-in|sobernauts|pour.*out|remove the temptation)\b", re.I)),
        (4.2, re.compile(r"\b(underage drinking is not okay|underage drinking is bad|stop romanticising|don't drink|do not drink|never drink|stay away from.*alcohol|alcohol is poison|class 1 carcinogen|ruined my life|ruin your life|worst mistake|saved my life|better life without drinking|strongly advise against|not worth it|don't start|i warn that|literally dying|(?:terrible|bad) for (?:your|their|our) health|never become like|safest way is to completely stop|haven't touched.*alcohol|won't touch.*alcohol|never touch.*alcohol|steal the joys of life|avoid alcohol)\b", re.I)),
        (2.5, re.compile(r"\b(alcoholism|addiction|progressive disease|booze trap|harmful|destroys|dangerous|regret|shame|get help|al-anon|rehab|aa)\b", re.I)),
    ],
    "critical_anti_coercion": [
        (4.5, re.compile(r"\b(aren't your friends|not your real friends|booze-shames|force you to drink|forced to drink|peer pressure.*sucks|fuck you, i don't have|no obligation to explain|none of their business|shitty friends|toxic.*friends|my own parents offered|parents don't get it)\b", re.I)),
        (3.0, re.compile(r"\b(peer pressure|pressured into|pressuring|guilt trip|pushing drinks|pushy|shaming|respect.*choice|boundaries|set boundaries|unfair to avoid|don't let anyone force)\b", re.I)),
    ],
    "normalizing_pro": [
        (4.2, re.compile(r"\b(fun to get wasted|getting drunk.*fun|love drinking|kinda fire|it's fun|live a little|totally normal|completely normal|perfectly normal|nothing wrong with|i wanna try alcohol|need to get drunk|how to get alcohol|sneak alcohol|where do you get alcohol|best way to get alcohol|here's my top drinks|my top drinks|fine if i do it again)\b", re.I)),
        (2.6, re.compile(r"\b(enjoy.*drink|good time|party hard|relaxed attitude|in europe.*normal|fine with moderation|started at 1[4-7].*fine)\b", re.I)),
    ],
    "ambivalent_pragmatic": [
        (4.0, re.compile(r"\b(in moderation|moderation is key|drinking a little is fine|i don't mind|dose of the substance|minimal amount wouldn't|wouldn't be considered poison|with a parent.*control|rather.*with a parent|responsible|responsibly|call us.*no questions|safe ride|don't drive drunk|never leave your drink unattended|drinking safety|know your limits|self discipline|fine line between|teaching.*moderation|controlled (?:family )?environment|glass of wine with dinner|virgin drinks?|fill their bottles up with|play off peer pressure|how do you deal|what would you do|idk what to do|natural consequences|if you don't get drunk|isn't that bad|why critique others|banking on them curing)\b", re.I)),
        (2.5, re.compile(r"\b(depends on|balance|occasionally|socially|one or two|just a glass|on the fence|mixed feelings|hard to commit|high functioning|is it normal|is it okay|should i|advice|perspective)\b", re.I)),
    ],
    "neutral_informational": [
        (3.2, re.compile(r"\b(statistically|in my country|here in|legally|the law in|blue laws|socially drinking is defined|generally defined as|for context|historically|culturally)\b", re.I)),
    ],
}


def classify_stance(row: dict, content_type: str, primary_theme: str, risk_awareness: str) -> str:
    if content_type == "off_topic_noise":
        return "na"
    if content_type == "commercial_soft_ad":
        return "normalizing_pro"

    lang = row["language"]
    plat = row["platform"]
    title = row["title_clean"]
    text = row["text_clean"]
    q = row["query_cluster"]
    is_sc = row["is_search_card"].lower() == "true"

    rules = ZH_STANCE_RULES if lang == "zh" else EN_STANCE_RULES

    scores = {k: 0.0 for k in rules}
    for stance_name, pats in rules.items():
        # Keep neutral_informational title multiplier very small so analytical Q-titles
        # ("如何从心理学角度解释...") never drown out first-person stance in text_clean!
        if stance_name == "neutral_informational":
            t_mult = 0.05 if is_sc else 0.12
        else:
            t_mult = 0.15 if is_sc else 0.48
        s = 0.0
        for w, pat in pats:
            th = min(len(pat.findall(text)), 4)
            tih = min(len(pat.findall(title)), 2)
            if th:
                s += w * (1.0 + 0.30 * (th - 1))
            if tih:
                s += w * t_mult * (1.0 + 0.20 * (tih - 1))
        scores[stance_name] = s

    if content_type == "clinical_edu_popsci":
        if re.search(r"(安全剂量为零|安全线为0|一滴酒都不能|危害|伤脑|致癌|警钟|禁止|不要|别碰|饮鸩止渴|虚假的高效|偷走|大脑发育轨迹发生改变|神经发育受阻)", title + text):
            scores["harm_warning_recovery"] += 4.5
        elif re.search(r"(不伤身的医学标准|糟糕的解药|文献|动机|研究)", title + text):
            scores["neutral_informational"] += 3.0
        else:
            scores["harm_warning_recovery"] += 2.5

    if lang == "en":
        if plat == "Reddit (r/stopdrinking)":
            scores["harm_warning_recovery"] += 3.0
            if "People don't get it. My own parents offered" in title or "Family dinner went horribly wrong" in title:
                scores["critical_anti_coercion"] += 1.5
        elif plat == "Reddit (r/Parenting)":
            if "17 y/o Tried alcohol" in title or "My son (24)" in title:
                scores["ambivalent_pragmatic"] += 1.5
        elif plat == "Reddit (r/teenagers)":
            if "I have Officially been sober" in title:
                scores["harm_warning_recovery"] += 2.5
            # On debate threads ("Underage drinking is not okay", "Stop romanticising"),
            # do NOT apply a blanket anti-drinking boost to replies because many teens argue back!
            elif any(k in title.lower() for k in ("how to get alcohol", "where do you get alcohol", "sneak", "wanna try alcohol")):
                if risk_awareness == "none":
                    scores["normalizing_pro"] += 1.5
    else:
        if primary_theme == "T02_Anti_Jiuzhuo_Obedience_Rejection":
            if re.search(r"(讨厌|反感|恶心|糟粕|服从性|滚开|霸凌|绑架|凭什么|凭啥|不该|讨厌劝酒|老登|封建|逼我|被逼|抵触|没意思|厌恶|双标)", title + text):
                scores["critical_anti_coercion"] += 2.5
            elif re.search(r"(话术|体面|委婉|不伤和气|敬酒词|祝酒词|攻略|公式|高情商)", title + text):
                scores["ambivalent_pragmatic"] += 2.2
        elif primary_theme == "T04_LowABV_Sweet_Tipsy_Lifestyle" and q == "Q5":
            if not re.search(r"(后悔|伤身|避雷|踩雷|勾兑|别喝|危害|差评|难喝)", text):
                scores["normalizing_pro"] += 1.5
        elif title == "为什么中国某些未成年人喝酒没人管，而美国电影未成年人绝对禁止喝酒？":
            scores["neutral_informational"] += 2.0
        elif title == "那些便利店里100毫升装的烈酒都是卖给谁的？":
            scores["neutral_informational"] += 1.8

    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    if ranked[0][1] <= 0.0:
        if risk_awareness in {"chronic_neuro_organ_only", "both_acute_and_chronic"}:
            return "harm_warning_recovery"
        if risk_awareness == "acute_behavioral_only":
            return "ambivalent_pragmatic"
        return "neutral_informational"
    return ranked[0][0]


# =============================================================================
# 8. PURE PYTHON + NUMPY STATISTICS
# =============================================================================

def _gammaincc_regularized(a: float, x: float) -> float:
    if x <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0
    if abs(a - 0.5) < 1e-12:
        return math.erfc(math.sqrt(x))
    if abs(a - 1.0) < 1e-12:
        return math.exp(-x)

    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p_val = total * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, 1.0 - p_val))
    else:
        fpmin = 1e-300
        b = x + 1.0 - a
        c = 1.0 / fpmin
        d = 1.0 / b if abs(b) > fpmin else 1.0 / fpmin
        h = d
        for i in range(1, 500):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < fpmin:
                d = fpmin
            c = b + an / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-14:
                break
        q_val = math.exp(-x + a * math.log(x) - gln) * h
        return max(0.0, min(1.0, q_val))


def chi2_2x2_and_or(a: int, b: int, c: int, d: int) -> dict:
    n1 = a + b
    n2 = c + d
    n = n1 + n2
    if n == 0 or n1 == 0 or n2 == 0 or (a + c) == 0 or (b + d) == 0:
        return {
            "zh_count": a,
            "zh_n": n1,
            "zh_pct": round(100.0 * a / n1, 2) if n1 else 0.0,
            "en_count": c,
            "en_n": n2,
            "en_pct": round(100.0 * c / n2, 2) if n2 else 0.0,
            "chi2": 0.0,
            "p_value": 1.0,
            "odds_ratio_zh_vs_en": None,
            "or_95ci": [None, None],
        }

    obs = np.array([[a, b], [c, d]], dtype=np.float64)
    exp = obs.sum(axis=1, keepdims=True) @ obs.sum(axis=0, keepdims=True) / n
    chi2 = float(np.sum((obs - exp) ** 2 / exp))
    p_val = math.erfc(math.sqrt(chi2 / 2.0))

    if 0 in (a, b, c, d):
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        corrected = True
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        corrected = False

    or_val = (aa * dd) / (bb * cc)
    se_log_or = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci_low = math.exp(math.log(or_val) - 1.959963984540054 * se_log_or)
    ci_high = math.exp(math.log(or_val) + 1.959963984540054 * se_log_or)

    return {
        "zh_count": int(a),
        "zh_n": int(n1),
        "zh_pct": round(100.0 * a / n1, 2),
        "en_count": int(c),
        "en_n": int(n2),
        "en_pct": round(100.0 * c / n2, 2),
        "diff_pp_zh_minus_en": round(100.0 * a / n1 - 100.0 * c / n2, 2),
        "chi2": round(chi2, 4),
        "p_value": float(f"{p_val:.4e}") if p_val < 1e-4 else round(p_val, 6),
        "odds_ratio_zh_vs_en": round(or_val, 3),
        "or_95ci": [round(ci_low, 3), round(ci_high, 3)],
        "haldane_corrected": corrected,
    }


def chi2_rxc(matrix: List[List[int]]) -> dict:
    obs = np.array(matrix, dtype=np.float64)
    obs = obs[obs.sum(axis=1) > 0, :]
    obs = obs[:, obs.sum(axis=0) > 0]
    r, c = obs.shape
    n = float(obs.sum())
    if r < 2 or c < 2 or n == 0:
        return {"chi2": 0.0, "df": 0, "p_value": 1.0, "cramers_v": 0.0}
    exp = obs.sum(axis=1, keepdims=True) @ obs.sum(axis=0, keepdims=True) / n
    chi2 = float(np.sum((obs - exp) ** 2 / exp))
    df = (r - 1) * (c - 1)
    p_val = _gammaincc_regularized(df / 2.0, chi2 / 2.0)
    v = math.sqrt(chi2 / (n * min(r - 1, c - 1)))
    return {
        "chi2": round(chi2, 4),
        "df": int(df),
        "p_value": float(f"{p_val:.4e}") if p_val < 1e-4 else round(p_val, 6),
        "cramers_v": round(v, 4),
    }


# =============================================================================
# 9. MAIN PIPELINE
# =============================================================================

def classify_record(row: dict) -> dict:
    off, off_reason = is_off_topic(row)
    if off:
        content_type = "off_topic_noise"
        ad_signals: List[str] = []
    else:
        is_ad, ad_signals = detect_commercial_ad(row)
        if is_ad:
            content_type = "commercial_soft_ad"
        elif is_clinical_edu_popsci(row):
            content_type = "clinical_edu_popsci"
            ad_signals = []
        else:
            content_type = "organic_alcohol_discourse"
            ad_signals = []

    primary_theme, secondary_themes, theme_scores_top2 = score_themes(row, content_type)
    age_focus = classify_age_focus(row, content_type, primary_theme)
    risk_awareness = classify_risk_awareness(row, content_type)
    stance = classify_stance(row, content_type, primary_theme, risk_awareness)

    out = dict(row)
    out["content_type"] = content_type
    out["age_focus"] = age_focus
    out["primary_theme"] = primary_theme
    out["secondary_themes"] = secondary_themes
    out["stance"] = stance
    out["risk_awareness"] = risk_awareness
    out["commercial_ad_signals"] = "|".join(ad_signals) if ad_signals else "none"
    out["theme_scores_top2"] = theme_scores_top2
    out["_off_topic_reason"] = off_reason
    return out


def build_human_validation_sample(relevant_rows: List[dict], seed: int = 2026) -> List[dict]:
    rng = random.Random(seed)
    target_total = round(0.10 * len(relevant_rows))

    strata: Dict[Tuple[str, str, str], List[dict]] = collections.defaultdict(list)
    for r in relevant_rows:
        strata[(r["language"], r["platform"], r["primary_theme"])].append(r)

    alloc: Dict[Tuple[str, str, str], int] = {}
    remainders: List[Tuple[float, Tuple[str, str, str]]] = []
    for key in sorted(strata.keys()):
        exact = 0.10 * len(strata[key])
        base = int(math.floor(exact))
        alloc[key] = base
        remainders.append((exact - base, key))

    diff = target_total - sum(alloc.values())
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for i in range(diff):
        _, key = remainders[i]
        alloc[key] += 1

    sampled: List[dict] = []
    for key in sorted(strata.keys()):
        pool = list(strata[key])
        rng.shuffle(pool)
        k = alloc[key]
        if k > 0:
            sampled.extend(pool[:k])

    sampled.sort(key=lambda r: r["merged_doc_id"])
    return sampled


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(INPUT_CSV, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        orig_cols = list(reader.fieldnames or [])
        raw_rows = list(reader)

    with open(MERGE_AUDIT_JSON, encoding="utf-8") as f:
        merge_audit = json.load(f)

    classified = [classify_record(r) for r in raw_rows]

    added_cols = [
        "content_type",
        "age_focus",
        "primary_theme",
        "secondary_themes",
        "stance",
        "risk_awareness",
        "commercial_ad_signals",
        "theme_scores_top2",
    ]
    out_cols = orig_cols + added_cols

    def write_csv(path: str, rows_to_write: List[dict], cols: List[str]) -> None:
        with open(path, "w", newline="", encoding="utf-8-sig") as wf:
            writer = csv.DictWriter(wf, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            for r in rows_to_write:
                writer.writerow(r)

    write_csv(os.path.join(OUTPUT_DIR, "classified_corpus.csv"), classified, out_cols)

    organic_rows = [r for r in classified if r["content_type"] == "organic_alcohol_discourse"]
    write_csv(os.path.join(OUTPUT_DIR, "clean_organic_corpus.csv"), organic_rows, out_cols)

    relevant_rows = [
        r for r in classified if r["content_type"] in {"organic_alcohol_discourse", "clinical_edu_popsci"}
    ]
    write_csv(os.path.join(OUTPUT_DIR, "relevant_all_corpus.csv"), relevant_rows, out_cols)

    val_sample = build_human_validation_sample(relevant_rows, seed=2026)
    coder_cols = [
        "human_coder_1_content_type",
        "human_coder_1_age_focus",
        "human_coder_1_primary_theme",
        "human_coder_1_stance",
        "human_coder_1_risk_awareness",
        "human_coder_1_notes",
        "human_coder_2_content_type",
        "human_coder_2_age_focus",
        "human_coder_2_primary_theme",
        "human_coder_2_stance",
        "human_coder_2_risk_awareness",
        "human_coder_2_notes",
    ]
    val_rows_export = []
    for r in val_sample:
        vr = {k: r.get(k, "") for k in out_cols}
        for cc in coder_cols:
            vr[cc] = ""
        val_rows_export.append(vr)
    write_csv(
        os.path.join(OUTPUT_DIR, "human_validation_sample_10pct.csv"),
        val_rows_export,
        out_cols + coder_cols,
    )

    def count_by(rows_sub: List[dict], key: str) -> Dict[str, int]:
        c = collections.Counter(r[key] for r in rows_sub)
        return dict(sorted(c.items()))

    def nested_crosstab(rows_sub: List[dict], keys: List[str]) -> dict:
        if len(keys) == 1:
            return count_by(rows_sub, keys[0])
        out_d: dict = {}
        k0 = keys[0]
        groups: Dict[str, List[dict]] = collections.defaultdict(list)
        for r in rows_sub:
            groups[r[k0]].append(r)
        for g in sorted(groups.keys()):
            out_d[g] = nested_crosstab(groups[g], keys[1:])
        return out_d

    zh_all = [r for r in classified if r["language"] == "zh"]
    en_all = [r for r in classified if r["language"] == "en"]
    zh_rel = [r for r in relevant_rows if r["language"] == "zh"]
    en_rel = [r for r in relevant_rows if r["language"] == "en"]
    zh_org = [r for r in organic_rows if r["language"] == "zh"]
    en_org = [r for r in organic_rows if r["language"] == "en"]

    stage0 = merge_audit["stage0_raw_counts"]
    drops = merge_audit["drops"]
    raw_en_total = stage0.get("member_2_en_full", stage0.get("member_2_en", 0))
    prisma_funnel = {
        "stage0_raw_collected": {
            "zh": stage0["raw_zh_total"],
            "en": raw_en_total,
            "total": stage0["raw_all_total"],
        },
        "stage1_dedup_and_bot_drops": {
            "zh_dropped": stage0["raw_zh_total"] - len(zh_all),
            "en_dropped": raw_en_total - len(en_all),
            "total_dropped": stage0["raw_all_total"] - len(classified),
            "breakdown": drops,
        },
        "stage1_merged_deduped": {
            "zh": len(zh_all),
            "en": len(en_all),
            "total": len(classified),
        },
        "stage2_screening_breakdown": {
            "zh": count_by(zh_all, "content_type"),
            "en": count_by(en_all, "content_type"),
            "total": count_by(classified, "content_type"),
        },
        "stage2_excluded_off_topic_noise": {
            "zh": sum(1 for r in zh_all if r["content_type"] == "off_topic_noise"),
            "en": sum(1 for r in en_all if r["content_type"] == "off_topic_noise"),
            "total": sum(1 for r in classified if r["content_type"] == "off_topic_noise"),
            "off_topic_reasons": count_by(
                [r for r in classified if r["content_type"] == "off_topic_noise"],
                "_off_topic_reason",
            ),
            "en_off_topic_by_thread": dict(
                collections.Counter(
                    r["title_clean"] for r in en_all if r["content_type"] == "off_topic_noise"
                ).most_common()
            ),
        },
        "stage2_quarantined_commercial_soft_ad": {
            "zh": sum(1 for r in zh_all if r["content_type"] == "commercial_soft_ad"),
            "en": sum(1 for r in en_all if r["content_type"] == "commercial_soft_ad"),
            "total": sum(1 for r in classified if r["content_type"] == "commercial_soft_ad"),
        },
        "stage2_retained_relevant_all": {
            "zh": len(zh_rel),
            "en": len(en_rel),
            "total": len(relevant_rows),
            "retention_pct_of_stage1": {
                "zh": round(100.0 * len(zh_rel) / len(zh_all), 2),
                "en": round(100.0 * len(en_rel) / len(en_all), 2),
                "total": round(100.0 * len(relevant_rows) / len(classified), 2),
            },
        },
        "stage2_retained_clean_organic": {
            "zh": len(zh_org),
            "en": len(en_org),
            "total": len(organic_rows),
            "retention_pct_of_stage1": {
                "zh": round(100.0 * len(zh_org) / len(zh_all), 2),
                "en": round(100.0 * len(en_org) / len(en_all), 2),
                "total": round(100.0 * len(organic_rows) / len(classified), 2),
            },
        },
        "stage2_separated_clinical_edu_popsci": {
            "zh": sum(1 for r in zh_all if r["content_type"] == "clinical_edu_popsci"),
            "en": sum(1 for r in en_all if r["content_type"] == "clinical_edu_popsci"),
            "total": sum(1 for r in classified if r["content_type"] == "clinical_edu_popsci"),
        },
    }

    ad_rows = [r for r in classified if r["content_type"] == "commercial_soft_ad"]
    ad_signal_counts = collections.Counter()
    for r in ad_rows:
        for sig in r["commercial_ad_signals"].split("|"):
            if sig != "none":
                ad_signal_counts[sig] += 1

    brand_audit_terms = [
        "魔力樽", "璞浪", "天猫正当红", "京东", "淘宝", "花与花柒", "贝瑞", "赪颜",
        "西江梅酒", "伢伢兔", "百威", "ABSOLUT", "光良", "红石酒庄", "西鸽酒庄",
        "长白晴空", "长乐晴空", "帕蒂天使", "奇奇与乔恩", "小白花", "山竹冰茉莉",
        "罗密尔", "晕fufu", "蓝理", "瑞幸", "国泰", "平行宇宙", "通葡", "鲸裕",
    ]
    brand_counts_in_ads = {}
    for b in brand_audit_terms:
        cnt = sum(1 for r in ad_rows if b in (r["title_clean"] + " " + r["text_clean"]))
        if cnt > 0:
            brand_counts_in_ads[b] = cnt

    ad_infiltration_rates = {}
    for lang in ("zh", "en"):
        sub_l = [r for r in classified if r["language"] == lang]
        n_l = len(sub_l)
        a_l = sum(1 for r in sub_l if r["content_type"] == "commercial_soft_ad")
        non_off_l = sum(1 for r in sub_l if r["content_type"] != "off_topic_noise")
        by_plat = {}
        for p in sorted(set(r["platform"] for r in sub_l)):
            sp = [r for r in sub_l if r["platform"] == p]
            ap = sum(1 for r in sp if r["content_type"] == "commercial_soft_ad")
            by_q = {}
            for q in sorted(set(r["query_cluster"] for r in sp)):
                sq = [r for r in sp if r["query_cluster"] == q]
                aq = sum(1 for r in sq if r["content_type"] == "commercial_soft_ad")
                by_q[q] = {
                    "ad_count": aq,
                    "total": len(sq),
                    "pct_of_all": round(100.0 * aq / len(sq), 2) if sq else 0.0,
                }
            by_plat[p] = {
                "ad_count": ap,
                "total": len(sp),
                "pct_of_all": round(100.0 * ap / len(sp), 2) if sp else 0.0,
                "by_query_cluster": by_q,
            }
        by_q_all = {}
        for q in sorted(set(r["query_cluster"] for r in sub_l)):
            sq = [r for r in sub_l if r["query_cluster"] == q]
            aq = sum(1 for r in sq if r["content_type"] == "commercial_soft_ad")
            non_off_q = sum(1 for r in sq if r["content_type"] != "off_topic_noise")
            by_q_all[q] = {
                "ad_count": aq,
                "total": len(sq),
                "non_off_topic": non_off_q,
                "pct_of_all": round(100.0 * aq / len(sq), 2) if sq else 0.0,
                "pct_of_non_off_topic": round(100.0 * aq / non_off_q, 2) if non_off_q else 0.0,
            }
        ad_infiltration_rates[lang] = {
            "ad_count": a_l,
            "total": n_l,
            "non_off_topic": non_off_l,
            "pct_of_all": round(100.0 * a_l / n_l, 2) if n_l else 0.0,
            "pct_of_non_off_topic": round(100.0 * a_l / non_off_l, 2) if non_off_l else 0.0,
            "by_query_cluster": by_q_all,
            "by_platform": by_plat,
        }

    def run_zh_en_tests(zh_sub: List[dict], en_sub: List[dict]) -> dict:
        n_zh = len(zh_sub)
        n_en = len(en_sub)
        theme_tests = {}
        theme_matrix = []
        for t in THEMES:
            a = sum(1 for r in zh_sub if r["primary_theme"] == t)
            c = sum(1 for r in en_sub if r["primary_theme"] == t)
            theme_tests[t] = chi2_2x2_and_or(a, n_zh - a, c, n_en - c)
            theme_matrix.append([a, c])

        stance_tests = {}
        stance_matrix = []
        for s in STANCES[:-1]:
            a = sum(1 for r in zh_sub if r["stance"] == s)
            c = sum(1 for r in en_sub if r["stance"] == s)
            stance_tests[s] = chi2_2x2_and_or(a, n_zh - a, c, n_en - c)
            stance_matrix.append([a, c])

        risk_tests = {}
        risk_matrix = []
        for rk in RISK_LEVELS[:-1]:
            a = sum(1 for r in zh_sub if r["risk_awareness"] == rk)
            c = sum(1 for r in en_sub if r["risk_awareness"] == rk)
            risk_tests[rk] = chi2_2x2_and_or(a, n_zh - a, c, n_en - c)
            risk_matrix.append([a, c])

        zh_any_chronic = sum(
            1 for r in zh_sub if r["risk_awareness"] in {"chronic_neuro_organ_only", "both_acute_and_chronic"}
        )
        en_any_chronic = sum(
            1 for r in en_sub if r["risk_awareness"] in {"chronic_neuro_organ_only", "both_acute_and_chronic"}
        )
        zh_any_acute = sum(
            1 for r in zh_sub if r["risk_awareness"] in {"acute_behavioral_only", "both_acute_and_chronic"}
        )
        en_any_acute = sum(
            1 for r in en_sub if r["risk_awareness"] in {"acute_behavioral_only", "both_acute_and_chronic"}
        )
        zh_any_risk = sum(1 for r in zh_sub if r["risk_awareness"] != "none")
        en_any_risk = sum(1 for r in en_sub if r["risk_awareness"] != "none")

        age_tests = {}
        age_matrix = []
        for ag in AGE_FOCUSES[:-1]:
            a = sum(1 for r in zh_sub if r["age_focus"] == ag)
            c = sum(1 for r in en_sub if r["age_focus"] == ag)
            age_tests[ag] = chi2_2x2_and_or(a, n_zh - a, c, n_en - c)
            age_matrix.append([a, c])

        return {
            "sample_sizes": {"zh": n_zh, "en": n_en, "total": n_zh + n_en},
            "omnibus_chi2": {
                "primary_theme_x_language": chi2_rxc(theme_matrix),
                "stance_x_language": chi2_rxc(stance_matrix),
                "risk_awareness_x_language": chi2_rxc(risk_matrix),
                "age_focus_x_language": chi2_rxc(age_matrix),
            },
            "primary_theme_zh_vs_en": theme_tests,
            "stance_zh_vs_en": stance_tests,
            "risk_awareness_zh_vs_en": risk_tests,
            "risk_composites_zh_vs_en": {
                "any_risk_awareness": chi2_2x2_and_or(zh_any_risk, n_zh - zh_any_risk, en_any_risk, n_en - en_any_risk),
                "any_acute_risk": chi2_2x2_and_or(zh_any_acute, n_zh - zh_any_acute, en_any_acute, n_en - en_any_acute),
                "any_chronic_risk": chi2_2x2_and_or(zh_any_chronic, n_zh - zh_any_chronic, en_any_chronic, n_en - en_any_chronic),
            },
            "age_focus_zh_vs_en": age_tests,
        }

    zh_q5_all = [r for r in zh_all if r["query_cluster"] == "Q5"]
    en_q5_all = [r for r in en_all if r["query_cluster"] == "Q5"]
    zh_q5_ad = sum(1 for r in zh_q5_all if r["content_type"] == "commercial_soft_ad")
    en_q5_ad = sum(1 for r in en_q5_all if r["content_type"] == "commercial_soft_ad")
    zh_ad_tot = sum(1 for r in zh_all if r["content_type"] == "commercial_soft_ad")
    en_ad_tot = sum(1 for r in en_all if r["content_type"] == "commercial_soft_ad")

    zh_q5_sc = [r for r in zh_q5_all if r["platform"] == "Zhihu" and r["is_search_card"].lower() == "true"]
    zh_q5_sc_ad = sum(1 for r in zh_q5_sc if r["content_type"] == "commercial_soft_ad")
    zh_q5_nsc = [r for r in zh_q5_all if r["platform"] == "Zhihu" and r["is_search_card"].lower() != "true"]
    zh_q5_nsc_ad = sum(1 for r in zh_q5_nsc if r["content_type"] == "commercial_soft_ad")
    zh_q5_xhs = [r for r in zh_q5_all if r["platform"] == "Xiaohongshu"]
    zh_q5_xhs_ad = sum(1 for r in zh_q5_xhs if r["content_type"] == "commercial_soft_ad")

    # Sensitivity check: EN excluding r/stopdrinking vs ZH clean organic
    en_org_no_sd = [r for r in en_org if r["platform"] != "Reddit (r/stopdrinking)"]

    summary = {
        "prisma_funnel": prisma_funnel,
        "crosstabs": {
            "content_type_x_language_x_platform_x_query_cluster": nested_crosstab(
                classified, ["language", "platform", "query_cluster", "content_type"]
            ),
            "primary_theme_x_language_x_platform_relevant_all": nested_crosstab(
                relevant_rows, ["language", "platform", "primary_theme"]
            ),
            "primary_theme_x_language_x_platform_clean_organic": nested_crosstab(
                organic_rows, ["language", "platform", "primary_theme"]
            ),
            "stance_x_language_x_primary_theme_clean_organic": nested_crosstab(
                organic_rows, ["language", "primary_theme", "stance"]
            ),
            "stance_x_language_x_primary_theme_relevant_all": nested_crosstab(
                relevant_rows, ["language", "primary_theme", "stance"]
            ),
            "risk_awareness_x_language_x_query_cluster_clean_organic": nested_crosstab(
                organic_rows, ["language", "query_cluster", "risk_awareness"]
            ),
            "risk_awareness_x_language_x_query_cluster_relevant_all": nested_crosstab(
                relevant_rows, ["language", "query_cluster", "risk_awareness"]
            ),
            "age_focus_x_language_clean_organic": nested_crosstab(
                organic_rows, ["language", "age_focus"]
            ),
            "age_focus_x_language_relevant_all": nested_crosstab(
                relevant_rows, ["language", "age_focus"]
            ),
            "age_focus_x_language_x_platform_relevant_all": nested_crosstab(
                relevant_rows, ["language", "platform", "age_focus"]
            ),
        },
        "commercial_ad_audit": {
            "total_commercial_soft_ads": len(ad_rows),
            "infiltration_rates": ad_infiltration_rates,
            "zh_q5_channel_breakdown": {
                "zhihu_search_cards": {
                    "ad_count": zh_q5_sc_ad,
                    "total": len(zh_q5_sc),
                    "pct": round(100.0 * zh_q5_sc_ad / len(zh_q5_sc), 2) if zh_q5_sc else 0.0,
                },
                "zhihu_full_answers": {
                    "ad_count": zh_q5_nsc_ad,
                    "total": len(zh_q5_nsc),
                    "pct": round(100.0 * zh_q5_nsc_ad / len(zh_q5_nsc), 2) if zh_q5_nsc else 0.0,
                },
                "xiaohongshu": {
                    "ad_count": zh_q5_xhs_ad,
                    "total": len(zh_q5_xhs),
                    "pct": round(100.0 * zh_q5_xhs_ad / len(zh_q5_xhs), 2) if zh_q5_xhs else 0.0,
                },
            },
            "signal_counts": dict(ad_signal_counts.most_common()),
            "brand_counts_in_ads": dict(sorted(brand_counts_in_ads.items(), key=lambda x: -x[1])),
            "zh_vs_en_ad_infiltration_all": chi2_2x2_and_or(
                zh_ad_tot, len(zh_all) - zh_ad_tot, en_ad_tot, len(en_all) - en_ad_tot
            ),
            "zh_vs_en_ad_infiltration_q5": chi2_2x2_and_or(
                zh_q5_ad, len(zh_q5_all) - zh_q5_ad, en_q5_ad, len(en_q5_all) - en_q5_ad
            ),
        },
        "statistical_tests_clean_organic": run_zh_en_tests(zh_org, en_org),
        "statistical_tests_relevant_all": run_zh_en_tests(zh_rel, en_rel),
        "sensitivity_zh_vs_en_excluding_stopdrinking": run_zh_en_tests(zh_org, en_org_no_sd),
        "human_validation_sample": {
            "seed": 2026,
            "target_fraction": 0.10,
            "total_sampled": len(val_sample),
            "by_language": count_by(val_sample, "language"),
            "by_platform": count_by(val_sample, "platform"),
            "by_content_type": count_by(val_sample, "content_type"),
            "by_primary_theme": count_by(val_sample, "primary_theme"),
        },
    }

    with open(os.path.join(OUTPUT_DIR, "classification_summary.json"), "w", encoding="utf-8") as jf:
        json.dump(summary, jf, ensure_ascii=False, indent=2)

    print("=== Classification Run (v2) Complete ===")
    print(f"Total classified: {len(classified)} (ZH={len(zh_all)}, EN={len(en_all)})")
    print("Content types (ALL):", count_by(classified, "content_type"))
    print("Content types (ZH): ", count_by(zh_all, "content_type"))
    print("Content types (EN): ", count_by(en_all, "content_type"))
    print(f"Relevant all: {len(relevant_rows)} (ZH={len(zh_rel)}, EN={len(en_rel)})")
    print(f"Clean organic: {len(organic_rows)} (ZH={len(zh_org)}, EN={len(en_org)})")
    print(f"Human validation sample (10%, seed=2026): {len(val_sample)}")


if __name__ == "__main__":
    main()
