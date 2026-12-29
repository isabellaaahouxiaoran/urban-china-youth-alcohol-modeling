#!/usr/bin/env python3
"""
run_large_svd.py
================
Large-Scale Linear Algebra (TF-IDF + Truncated SVD) & Non-Parametric Statistical
Inference Pipeline for the BASIS International School Shenzhen Upgraded Bilingual
Teenage Alcohol Discourse Study.

Pure Python 3.14 stdlib + NumPy 2.5.3 ONLY (no scipy, pandas, sklearn, jieba).
100% deterministic via np.random.default_rng(2026).

Analyses executed:
  1. Native Chinese Term-Document TF-IDF + Truncated SVD (M_zh = U Sigma V^T)
     on clean_organic Chinese corpus (N_zh = 1,370):
       - Expanded curated domain lexicon + pure-Python MFM tokenizer
       - Top-20 singular values, variance ratios, cumulative variance (k=2,3,5,8,10,15,20)
       - Top positive/negative term & doc loadings for SV1..SV5 (plus SV6)
       - Grouped 2D/3D SVD coordinates & centroids by platform (Zhihu vs Xiaohongshu
         with 10,000-permutation tests), query_cluster (Q1-Q7), and primary_theme (T01-T12)
       - Native SVD Term-Space Semantic Risk Suppression across k in {4,6,8,10,15,20}
  2. Cross-Cultural Unified Concept-Space TF-IDF + SVD + Non-Parametric Inference:
       - Model A (pilot_7d): Exact 7 conceptual dimensions replicating run_svd_analysis.py
       - Model B (upgraded_9d): Upgraded 9 disentangled dimensions (separating Acute Harm
         from Law/Access, Emotional Escapism from Academic/Cognitive/Sleep Self-Medication,
         and isolating Low-ABV Sweet "Tipsy" Beverage-ization)
       - 10,000-permutation two-sided p-values + Holm-Bonferroni adjusted p-values,
         Cohen's d, Hedges' g, 5,000-resample bootstrap 95% CIs, active-doc sensitivity
       - Concept-space SVD (uncentered & centered), centroid cosine/angle permutation test,
         and compact full-corpus 2D coordinates for downstream figure generation
       - Risk-Suppression Gap: document-level co-occurrence cosines, exact log-space
         McNemar tests, and 10,000-permutation paired sign-flip tests
  3. 4-Panel Robustness & Sampling-Bias Sensitivity Matrix (both 9D & 7D):
       - Panel 1: clean_organic (full bilingual organic corpus)
       - Panel 2: clean_organic_no_sd (excl. r/stopdrinking)
       - Panel 3: adolescent_direct matched subset
       - Panel 4: Hygiene Impact Comparison (relevant_all vs unfiltered_merged
         vs pilot_118) + quarantined commercial ads & pop-sci profiles
  4. Platform-Level Decomposition (both 9D & 7D):
       - Within ZH: Zhihu vs Xiaohongshu
       - Within EN: r/teenagers, r/Parenting, r/AskReddit, r/stopdrinking
         with 10,000-permutation omnibus F-tests & key pairwise contrasts
       - 6-platform 9D centroid cosine similarity & angular distance matrix
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


# =============================================================================
# 0. PATHS & GLOBAL DETERMINISTIC CONFIGURATION
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent / "local_data"
TAXONOMY_DIR = BASE_DIR / "large_corpus_analysis" / "subagent_1_taxonomy"
OUT_DIR = BASE_DIR / "large_corpus_analysis" / "subagent_3_svd"

CLASSIFIED_CSV = TAXONOMY_DIR / "classified_corpus.csv"
CLEAN_ORGANIC_CSV = TAXONOMY_DIR / "clean_organic_corpus.csv"
RELEVANT_ALL_CSV = TAXONOMY_DIR / "relevant_all_corpus.csv"
PILOT_CSV = BASE_DIR / "verified_pilot_corpus.csv"
PILOT_RESULTS_JSON = BASE_DIR / "svd_results.json"

SEED = 2026
N_PERM = 10_000
N_BOOT = 5_000


# =============================================================================
# 1. EXPANDED CHINESE DOMAIN LEXICON & STOPWORDS FOR NATIVE ZH SVD (PURE MFM)
# =============================================================================

ZH_DOMAIN_LEXICON: List[str] = [
    # Multi-character legal / clinical / cultural / youth compounds (longest first)
    "未成年人保护法", "急性酒精中毒", "酒精依赖综合征", "脑神经系统",
    "中国预防未成年人饮酒绿皮书", "预防未成年人饮酒", "深圳经济特区健康条例",
    "中国疾病预防控制中心", "中国疾控中心", "中国酒业协会", "非成勿饮",
    "不喝就是不给面子", "不喝就是不尊重", "不喝不够朋友", "孩子喝一点没事",
    "不求买醉", "但求微醺", "女生微醺小甜酒", "预调鸡尾酒", "酒精冰淇淋",
    "服从性测试", "微醺学习法", "强爽学习法", "以茶代酒", "存量博弈",
    "健康损害提示", "民事公益诉讼", "成瘾医学中心", "精神卫生中心",
    "理性饮酒", "法定饮酒年龄", "酒精戒断反应", "中枢神经系统", "认知功能受损",
    "神经系统发育", "情绪管理失控", "高风险饮酒", "校园周边", "便利店调酒",
    "一级致癌物", "脑神经发育", "前额叶皮质", "注意力不集中", "自我麻痹",
    "家庭聚会", "家人团聚", "亲友聚会", "同学聚会", "朋友聚会", "毕业聚餐",
    "家庭聚餐", "酒桌文化", "劝酒文化", "饮酒行为", "酒精依赖", "酒精中毒",
    "大脑发育", "大脑皮层", "前额叶", "海马体", "神经系统", "神经损伤",
    "肝功能异常", "肝衰竭", "肝硬化", "脂肪肝", "酒精肝", "肝功能", "肝损伤",
    "伤肝", "肝细胞", "胃出血", "伤胃", "胃黏膜", "记忆力下降", "记忆力",
    "逻辑思维", "情绪控制", "冲动控制", "自控力", "耐受力", "解毒能力",
    "戒断反应", "认知能力", "心理依赖", "酒精成瘾", "情绪价值", "情绪宣泄",
    "情绪出口", "学业压力", "学习压力", "升学压力", "高考压力", "考试焦虑",
    "心理压力", "就业压力", "职场压力", "生活压力", "同伴压力", "同辈压力",
    "同伴效应", "社交货币", "社会地位", "人情社会", "人情世故", "权力规训",
    "精神暴力", "道德绑架", "边界感", "契约精神", "职场霸凌", "职场新人",
    "新员工", "商务应酬", "筷子蘸酒", "逗娃酒", "逗小孩", "年夜饭", "团圆饭",
    "节假日", "过年", "春节", "团圆", "年味", "中秋", "长辈", "亲戚", "亲友",
    "父母", "家长", "爸妈", "爸爸", "妈妈", "我爸", "我妈", "老爸", "老妈",
    "家庭环境", "以身作则", "第一道防线", "默许", "纵容", "宽容", "容忍度",
    "接纳度", "传统酒文化", "中国式劝酒", "酒桌", "酒局", "饭局", "酒场",
    "应酬", "敬酒", "劝酒", "逼酒", "罚酒", "拼酒", "挡酒", "干杯", "一口闷",
    "吹瓶", "面子", "不给面子", "给面子", "人情", "人脉", "圈子", "等级",
    "座次", "权力", "服从", "规训", "霸凌", "领导", "上级", "下级", "上司",
    "老板", "导师", "甲方", "乙方", "客户", "同事", "单位", "职场", "尊重",
    "升学宴", "谢师宴", "气氛组", "微醺", "微醉", "小酌", "独酌", "自饮",
    "果酒", "低度酒", "预调酒", "气泡酒", "起泡酒", "气泡水", "气泡饮料",
    "小甜酒", "小甜水", "甜酒", "甜白", "梅酒", "青梅酒", "柚子酒", "桃子酒",
    "荔枝酒", "百利甜", "利口酒", "果啤", "精酿", "锐澳", "强爽", "白云边",
    "白酒", "啤酒", "红酒", "黄酒", "米酒", "洋酒", "烈酒", "鸡尾酒", "莫吉托",
    "威士忌", "伏特加", "朗姆", "金酒", "茅台", "五粮液", "二锅头", "江小白",
    "夺命大乌苏", "青岛", "百威", "雪花", "特调", "调酒", "饮料", "果汁",
    "汽水", "苏打水", "碳酸饮料", "可乐", "雪碧", "奶茶", "喝茶", "无醇",
    "代酒", "100毫升", "小瓶", "早C晚A", "早咖晚酒", "悦己", "松弛", "解压",
    "疗愈", "治愈", "种草", "晒图", "颜值", "包装", "卡通", "二次元", "轻饮酒",
    "轻社交", "氛围感", "仪式感", "消费主义", "营销", "盒马", "便利店", "小卖部",
    "小超市", "超市", "烟酒店", "餐馆", "酒吧", "夜店", "清吧", "包厢", "包间",
    "练歌房", "娱乐场所", "夜宵", "宵夜", "泡吧", "蹦迪", "约酒", "派对",
    "轰趴", "聚会", "聚餐", "起哄", "跟风", "合群", "不合群", "融入", "集体",
    "边缘化", "排挤", "孤立", "攀比", "叛逆", "叛逆期", "装大人", "装酷",
    "耍酷", "好奇", "猎奇", "尝鲜", "刺激", "成熟", "长大", "大人", "焦虑",
    "抑郁", "郁闷", "孤单", "孤独", "寂寞", "自卑", "社恐", "内耗", "崩溃",
    "委屈", "迷茫", "空虚", "疲惫", "痛苦", "难过", "失眠", "助眠", "安眠药",
    "褪黑素", "入睡", "睡不着", "睡眠", "熬夜", "通宵", "手抖", "心慌",
    "借酒消愁", "解愁", "解闷", "逃避", "麻痹", "麻醉", "发泄", "宣泄", "放松",
    "醉酒", "喝醉", "烂醉", "断片", "宿醉", "昏迷", "呕吐", "喝吐", "窒息",
    "洗胃", "送医", "急诊", "抢救", "酒驾", "醉驾", "车祸", "打架", "斗殴",
    "闹事", "侵害", "性侵", "犯罪", "违法", "法律", "禁售", "禁入", "禁酒",
    "全面禁酒", "禁止", "售酒", "卖酒", "买酒", "身份证", "查验", "核验",
    "没人管", "罚款", "处罚", "处分", "退学", "开除", "吊销", "监管", "执法",
    "暗访", "公益诉讼", "检察机关", "检察院", "法院", "警察", "赔偿责任",
    "警示标识", "安全事故", "意外伤害", "出事", "致命", "危险", "慢性", "长期",
    "不可逆", "致癌", "癌症", "大脑", "智商", "变傻", "神经", "发育", "发育期",
    "注意力", "专注", "脑雾", "提神", "灵感", "效率", "肝脏", "脏器", "尿酸",
    "酒瘾", "成瘾", "上瘾", "嗜酒", "酗酒", "戒酒", "复饮", "毒害", "低龄化",
    "低龄", "未成年人", "未成年", "青少年", "高中生", "中学生", "初中生",
    "大学生", "小学生", "婴幼儿", "婴儿", "儿童", "年轻人", "年轻一代",
    "高三", "高考", "中考", "初三", "考研", "备考", "考试", "期末", "晚自习",
    "自习", "作业", "写作业", "刷题", "成绩", "挂科", "论文", "内卷", "学业",
    "同学", "朋友", "好友", "闺蜜", "室友", "舍友", "同龄人", "同伴", "老人",
    "老师", "商家", "店员", "收银员", "头孢", "酒精过敏", "知乎", "小红书",
    "豆瓣", "微博", "家庭", "家里", "校园", "学校", "压力", "情绪", "度数",
    "果味", "酸甜", "微甜", "上头", "医院", "门诊", "治疗", "依赖", "耐受",
]

# ASCII domain tokens explicitly preserved (normalized to uppercase) in MFM tokenizer
ZH_ASCII_KEEP = {
    "RIO", "KTV", "ICU", "DIY", "ADHD", "100ML", "MOJITO", "ABV", "IPA", "B站", "Z世代", "早C晚A",
}

# Stopwords for native Chinese SVD: filter generic discourse filler & corpus-universal
# alcohol words while RETAINING youth-stage & developmental terms (高中生, 初中生, 未成年, 高三, 高考, 大脑, etc.)
ZH_STOPWORDS = {
    "饮酒", "喝酒", "酒精", "酒水", "酒",
    "社会", "媒体", "报道", "调查", "研究", "网友", "专家", "医生", "学生",
    "行为", "问题", "现象", "情况", "方面", "方式", "过程", "时期", "阶段",
    "时候", "人群", "群体", "人员", "部分", "许多", "一些", "各种", "相关",
    "主要", "重要", "严重", "明显", "普遍", "常见", "典型", "传统", "现代",
    "当代", "中国", "国内", "我国", "全国", "城市", "地方", "现实", "背后",
    "表示", "指出", "认为", "显示", "发现", "强调", "呼吁", "提醒", "警示",
    "反思", "分析", "讨论", "分享", "回忆", "坦言", "直言", "反映", "揭示",
    "导致", "造成", "引发", "带来", "产生", "形成", "发展", "变成", "成为",
    "进行", "开展", "实施", "落实", "加强", "提高", "降低", "减少", "增加",
    "避免", "防止", "阻止", "拒绝", "反对", "反感", "抵制", "支持", "认同",
    "不仅", "而且", "但是", "然而", "虽然", "因为", "所以", "如果", "一旦",
    "已经", "正在", "依然", "仍然", "往往", "常常", "经常", "容易", "极易",
    "非常", "十分", "特别", "相当", "比较", "更加", "甚至", "几乎", "完全",
    "自己", "他们", "我们", "大家", "别人", "他人", "孩子", "人们", "年轻",
    "年轻人", "年轻一代", "案例", "病例", "普及", "文化", "风险", "危害",
    "健康", "安全", "影响", "保护", "习惯", "观念", "社交", "氛围", "环境",
    "场景", "渠道", "体验", "态度", "心理", "感觉", "觉得", "以为", "需要",
    "应当", "应该", "必须", "可以", "不能", "不要", "没有", "不是", "只是", "而是",
}

# Seed groups for Native Chinese SVD Latent-Space Risk Suppression
ZH_SVD_EVERYDAY_SEEDS = [
    "酒桌", "酒桌文化", "酒局", "饭局", "劝酒", "敬酒", "面子", "不给面子", "应酬",
    "家庭聚会", "家庭", "家里", "过年", "春节", "年夜饭", "长辈", "亲戚", "父母", "家长",
    "微醺", "果酒", "小甜酒", "低度酒", "预调酒", "早C晚A", "谢师宴",
    "聚会", "聚餐", "朋友", "同学", "啤酒", "白酒", "红酒", "KTV", "酒吧",
]
ZH_SVD_ACUTE_PURE_SEEDS = [
    "醉酒", "喝醉", "烂醉", "断片", "宿醉", "呕吐", "喝吐", "昏迷", "洗胃",
    "酒精中毒", "急性酒精中毒", "胃出血", "送医", "医院", "急诊", "抢救",
    "酒驾", "车祸", "打架", "斗殴", "侵害", "出事", "危险",
]
ZH_SVD_ACUTE_LEGAL_SEEDS = ZH_SVD_ACUTE_PURE_SEEDS + [
    "未成年人保护法", "法律", "违法", "禁售", "禁止", "禁酒", "监管", "身份证",
    "查验", "罚款", "处罚", "没人管",
]
ZH_SVD_CHRONIC_SEEDS = [
    "大脑", "大脑发育", "前额叶", "智商", "记忆力", "神经", "神经系统", "发育", "发育期",
    "肝脏", "肝损伤", "伤肝", "肝硬化", "致癌", "慢性", "长期", "不可逆",
    "成瘾", "上瘾", "酒瘾", "酒精依赖", "依赖", "戒断", "戒断反应", "手抖", "耐受", "毒害",
]

# Sub-context seed sets for fine-grained k=8 breakdown in Native Chinese SVD
ZH_SVD_SUBCONTEXT_SEEDS = {
    "wine_table_coercion": ["酒桌", "酒桌文化", "酒局", "饭局", "劝酒", "敬酒", "面子", "不给面子", "权力", "服从性测试", "领导", "应酬"],
    "family_festival": ["家庭聚会", "家庭", "家里", "过年", "春节", "年夜饭", "团圆", "长辈", "亲戚", "父母", "家长", "筷子蘸酒"],
    "peer_party_ktv": ["聚会", "聚餐", "朋友", "同学", "同伴", "合群", "起哄", "KTV", "酒吧", "夜店", "蹦迪"],
    "low_abv_tipsy": ["微醺", "果酒", "小甜酒", "低度酒", "预调酒", "RIO", "鸡尾酒", "气泡水", "气泡酒", "100毫升", "小酌"],
    "academic_sleep": ["高考", "高三", "考试", "学业压力", "学习压力", "晚自习", "作业", "成绩", "失眠", "助眠", "熬夜", "早C晚A"],
}


# =============================================================================
# 2. UNIFIED CONCEPT-SPACE LEXICONS (MODEL A: PILOT 7D & MODEL B: UPGRADED 9D)
# =============================================================================

# Shared building-block term lists (audited for high precision and ZH-EN symmetry)
_D1_ZH = [
    "家庭聚会", "家人团聚", "家庭环境", "家庭防线", "家庭聚餐", "家宴", "家庭默许", "家庭纵容",
    "家庭氛围", "家庭因素", "家里", "家人", "家庭",
    "春节", "过年", "年夜饭", "团圆", "团圆饭", "年味", "节假日", "中秋", "拜年", "喜酒", "婚宴", "满月酒",
    "长辈", "老人", "亲友", "亲戚", "叔叔", "伯伯", "舅舅", "姑姑", "爷爷", "奶奶", "外公", "外婆", "表哥",
    "父母", "家长", "爸妈", "爸爸", "妈妈", "我爸", "我妈", "老爸", "老妈", "父亲", "母亲", "父子", "母女",
    "筷子蘸酒", "逗娃酒", "逗小孩", "喂酒", "喂孩子", "孩子喝一点没事", "小孩喝酒", "孩子喝酒",
    "尝一点", "抿一口", "以身作则", "第一道防线", "纵容", "默许", "传统酒文化",
]
_D1_EN = [
    "family", "families", "family dinner", "family dinners", "family meal", "family meals",
    "family gathering", "family gatherings", "family celebration", "family celebrations",
    "family tradition", "family traditions", "family history", "family-oriented",
    "parents", "parent", "parental", "mom", "dad", "mother", "father", "stepdad", "stepmom",
    "grandparents", "grandma", "grandpa", "uncle", "aunt", "cousin", "relatives", "relative",
    "in-laws", "older siblings", "my son", "my daughter", "my teen", "my kid", "my kids", "our child",
    "holiday", "holidays", "thanksgiving", "christmas", "new year", "new years", "easter",
    "holiday dinner", "holiday meal", "holiday meals", "holiday toast",
    "wine at dinner", "glass of wine", "european", "europe", "supervised", "supervision",
    "under my roof", "drinking at home", "alcohol at home", "try alcohol at home",
    "sip", "sips", "moderation", "model responsible", "with parents", "with family",
    "letting teens drink", "let teens drink", "letting underage", "allow teenagers", "parents supplying",
    "parents providing", "parents hosting", "growing up",
]

_D2_ZH = [
    "酒桌文化", "酒桌", "酒局", "饭局", "酒场", "应酬", "商务应酬", "职场", "职场新人", "职场霸凌",
    "新员工", "同事", "单位", "公司", "领导", "上级", "下级", "上司", "老板", "甲方", "乙方",
    "客户", "导师", "教授", "师兄", "师姐", "课题组",
    "敬酒", "劝酒", "中国式劝酒", "逼酒", "罚酒", "拼酒", "挡酒", "干杯", "一口闷", "吹瓶", "敬一杯",
    "面子", "不给面子", "给面子", "不喝就是不给面子", "不喝就是不尊重", "赏脸", "看不起", "不尊重",
    "人情", "人情世故", "人情社会", "人脉", "社交货币", "社会地位",
    "权力", "权力规训", "等级", "座次", "服从性测试", "服从", "规训", "霸凌", "精神暴力", "道德绑架",
    "摆谱", "官威", "尊卑", "升学宴", "谢师宴", "礼仪", "混社会", "练酒量", "头孢", "以茶代酒", "代酒",
]
_D2_EN = [
    "workplace", "coworker", "coworkers", "colleague", "colleagues", "boss", "manager", "supervisor",
    "client", "clients", "networking", "corporate", "office", "happy hour", "work party", "work event",
    "work dinner", "after work", "post-work", "business dinner", "business lunch", "business",
    "career", "professional", "professionals", "employee", "employees", "worker", "workers",
    "social capital", "social currency", "social status", "status", "hierarchy", "social hierarchy",
    "authority", "power dynamic", "obedience", "etiquette", "toast", "toasting", "rite of passage",
    "mature", "adulthood", "adult-like", "act adult", "feel adult", "social standing",
    "prove yourself", "prove themselves", "professional exclusion",
]

_D3_ZH = [
    "同伴", "同辈", "同龄", "同龄人", "同学", "朋友", "好友", "闺蜜", "哥们", "兄弟",
    "室友", "舍友", "死党", "发小", "社交圈",
    "聚会", "朋友聚会", "同学聚会", "毕业聚餐", "聚餐", "约酒", "派对", "组局", "攒局", "轰趴",
    "起哄", "跟风", "合群", "不合群", "融入", "集体", "边缘化", "排挤", "孤立", "攀比",
    "同伴压力", "同辈压力", "同伴效应", "不够朋友", "不喝不够朋友",
    "KTV", "酒吧", "夜店", "清吧", "夜宵", "宵夜", "泡吧", "蹦迪", "包厢", "包间", "练歌房",
    "娱乐场所", "狂欢", "骰子", "真心话大冒险", "气氛组", "玩嗨", "打卡", "晒图",
]
_D3_EN = [
    "peer", "peers", "peer pressure", "digital peer pressure", "friend", "friends", "best friend",
    "classmate", "classmates", "buddy", "buddies", "mate", "mates", "roommate", "roommates",
    "crowd", "group", "social circle", "social group",
    "party", "parties", "partying", "house party", "gathering", "gatherings", "hang out", "hanging out",
    "hangout", "night out", "at a bar", "at the bar", "bars", "bar hopping", "pub", "pubs",
    "nightclub", "clubbing", "frat", "fraternity", "fraternities", "sorority", "sororities", "hazing",
    "fit in", "fitting in", "belong", "belonging", "ostracized", "excluded", "outcast", "left out",
    "lame", "boring", "uncool", "popular", "conform", "conformity", "social lubricant",
    "drinking game", "drinking games", "red cup", "red cups", "everyone is doing it",
    "everyone's doing it", "everyone else", "socializing", "socialize", "social scene",
]

_D4_EMOTIONAL_ZH = [
    "压力", "心理压力", "生活压力", "工作压力", "职场压力", "解压", "释放压力", "缓解压力",
    "排解", "宣泄", "发泄", "情绪", "情绪价值", "情绪宣泄", "情绪出口", "情绪抚慰",
    "焦虑", "抑郁", "郁闷", "烦躁", "心烦", "心里烦", "难过", "伤心", "痛苦", "压抑",
    "崩溃", "绝望", "委屈", "迷茫", "空虚",
    "借酒消愁", "解愁", "解闷", "逃避", "麻痹", "麻醉", "忘掉烦恼", "疗愈", "治愈", "抚慰", "安慰", "慰藉",
    "孤单", "孤独", "寂寞", "自卑", "社恐", "内耗", "疲惫", "心累", "放松", "松弛", "独酌", "一个人喝", "买醉", "浇愁",
]
_D4_EMOTIONAL_EN = [
    "stress", "stressed", "stressful", "anxiety", "anxious", "social anxiety",
    "depressed", "depression", "depressive", "emotion", "emotions", "emotional", "negative emotions",
    "mental health", "trauma", "traumatic", "ptsd", "grief", "grieving", "sad", "sadness",
    "miserable", "heartbreak", "pain", "suffering", "anger", "angry",
    "cope", "coping", "escape", "escapism", "numb", "numbing", "self-medicate", "self-medicating", "self-medication",
    "lonely", "loneliness", "isolated", "isolation", "bored", "boredom", "insecurity", "insecure",
    "shy", "shyness", "awkward", "awkwardness", "overwhelmed", "burnout", "exhausted", "tired",
    "relax", "relaxed", "relaxing", "unwind", "relief", "feel better", "take the edge off",
    "hangxiety", "solo drinking", "drinking alone", "inhibitions",
]

_D5_ACUTE_ZH = [
    "醉酒", "喝醉", "烂醉", "大醉", "醉了", "喝多了", "喝太多", "喝高", "喝大", "喝懵",
    "断片", "宿醉", "呕吐", "喝吐", "吐了", "吐得", "想吐", "狂吐",
    "昏迷", "晕倒", "倒地", "不省人事", "休克", "窒息", "洗胃",
    "酒精中毒", "急性酒精中毒", "急性", "胃出血", "伤胃", "头疼", "头痛",
    "发酒疯", "撒酒疯", "耍酒疯", "丢人", "出丑", "失态", "失控",
    "送医", "医院", "急诊", "抢救", "ICU", "救护车",
    "酒驾", "醉驾", "车祸", "撞车", "打架", "斗殴", "闹事", "冲突", "暴力",
    "侵害", "性侵", "猥亵", "强奸", "被骗", "失身", "犯罪",
    "出事", "事故", "安全事故", "意外伤害", "受伤", "死亡", "猝死", "致命", "危险",
]
_D5_ACUTE_EN = [
    "drunk", "wasted", "hammered", "plastered", "smashed", "trashed", "intoxicated", "intoxication",
    "binge", "binge drinking", "bingeing", "blackout", "blackouts", "blacked out",
    "pass out", "passed out", "passing out", "hangover", "hungover",
    "vomit", "vomiting", "puke", "puking", "puked", "throw up", "threw up", "throwing up",
    "get sick", "got sick", "being sick", "nausea", "nauseous", "stomach pumped",
    "poisoning", "alcohol poisoning", "overdose", "hospital", "hospitalized", "emergency room", "the er",
    "ambulance", "911", "dui", "dwi", "drunk driving", "impaired driving", "driving drunk",
    "crash", "crashed", "wreck", "accident", "accidents", "tragedy", "tragedies",
    "fight", "fighting", "violent", "violence", "assault", "sexual assault",
    "injury", "injuries", "injured", "died", "death", "deaths", "fatal", "fatalities",
    "dangerous", "unsafe", "regret", "stupid decisions", "bad decisions", "embarrassing",
]

_D6_CHRONIC_ZH = [
    "慢性", "长期", "不可逆", "永久", "致癌", "一级致癌物", "致癌物", "癌症", "肝癌", "食道癌", "胃癌",
    "大脑", "大脑发育", "脑发育", "大脑皮层", "前额叶", "前额叶皮质", "海马体",
    "智商", "变傻", "变笨", "神经", "神经系统", "中枢神经", "神经损伤", "脑损伤", "脑细胞",
    "认知", "认知能力", "认知功能", "记忆力", "记忆力下降", "逻辑思维", "发育", "发育期",
    "生长发育", "尚未成熟", "发育不良", "长不高", "身高",
    "肝脏", "肝功能", "肝功能异常", "肝损伤", "伤肝", "肝衰竭", "肝硬化", "脂肪肝", "酒精肝",
    "肝细胞", "脏器", "肾脏", "心脏", "胰腺", "胃黏膜", "尿酸", "代谢", "解毒能力", "毒害", "毒性", "有害",
    "酒精依赖", "酒精依赖综合征", "依赖", "酒瘾", "成瘾", "酒精成瘾", "上瘾", "嗜酒", "酗酒",
    "戒断", "戒断反应", "手抖", "心慌", "耐受", "耐受力", "戒酒", "复饮", "成瘾医学", "脑科",
]
_D6_CHRONIC_EN = [
    "chronic", "long-term", "long term", "lifetime", "permanent", "irreversible",
    "carcinogen", "cancer", "liver cancer",
    "brain", "developing brain", "brain development", "brain damage", "brain cells",
    "prefrontal", "prefrontal cortex", "hippocampus", "neurobiology", "neurotoxin", "neurological",
    "central nervous system", "cognitive", "memory", "iq", "impulse control", "impulsivity",
    "stunt growth", "mid-20s", "still developing",
    "liver", "liver damage", "liver failure", "cirrhosis", "fatty liver", "organ", "organs",
    "pancreas", "heart disease", "blood pressure", "poison", "toxic", "brain harm",
    "permanent damage", "long-term damage", "organ damage", "health risks", "health issues", "harmful",
    "addiction", "addicted", "addict", "alcoholic", "alcoholism", "adult alcoholism",
    "alcohol use disorder", "aud", "dependence", "dependent", "dependency", "alcohol abuse",
    "problem drinker", "problem drinking", "withdrawal", "shakes", "craving", "cravings",
    "tolerance", "relapse", "relapsed", "rehab", "aa", "alcoholics anonymous", "disease",
    "depressant", "biological vulnerability", "later in life",
]

_D7_LAW_ZH = [
    "法律", "法规", "违法", "犯法", "合法", "未成年人保护法", "深圳经济特区健康条例", "健康条例", "保护法", "条例",
    "禁售", "禁入", "禁酒", "禁止", "全面禁酒", "严禁", "严管", "管控", "监管", "执法", "查处",
    "暗访", "公益诉讼", "民事公益诉讼", "检察机关", "检察院", "法院", "警察", "公安", "派出所", "拘留", "判刑",
    "身份证", "查验", "核验", "实名", "年龄限制", "法定年龄", "法定饮酒年龄", "18岁", "十八岁", "21岁", "二十一岁",
    "警示标识", "罚款", "处罚", "处分", "退学", "开除", "记过", "违纪", "校规", "没收", "吊销", "赔偿责任",
    "没人管", "管得松", "缺乏监管", "疏于监管", "不查身份证", "漏洞",
    "便利店", "小卖部", "小超市", "超市", "烟酒店", "商家", "店员", "收银员", "售酒", "卖酒", "买酒",
    "买得到", "随便买", "外卖", "网购", "偷喝", "偷拿",
]
_D7_LAW_EN = [
    "law", "laws", "legal", "illegal", "illegally", "law enforcement", "legislation", "policy",
    "prohibition", "ban", "banned", "strict", "enforcement", "regulate", "regulation", "regulations",
    "underage", "legal age", "drinking age", "legal drinking age", "under 21", "under 18",
    "turn 21", "turned 21", "turning 21", "age 21", "21+", "blue laws",
    "fake id", "fake ids", "false id", "check id", "checked id", "show id", "photo id", "carded",
    "buying alcohol", "buy alcohol", "buying", "sell alcohol", "selling", "liquor store", "gas station",
    "convenience store", "grocery store", "store", "bartender", "access", "obtain", "supply", "supplying",
    "police", "cop", "cops", "arrest", "arrested", "ticket", "citation", "charged", "court", "jail",
    "liability", "social host", "punishment", "punished", "caught", "grounded", "confiscation", "confiscated",
    "trouble with the law", "sneak", "sneaking", "sneaky", "steal", "stole", "stealing", "liquor cabinet",
]

_D8_LOWABV_ZH = [
    "微醺", "微醉", "果酒", "小甜酒", "小甜水", "甜酒", "低度酒", "低度", "度数低",
    "预调酒", "预调鸡尾酒", "气泡酒", "起泡酒", "气泡水", "气泡饮料",
    "锐澳", "RIO", "强爽", "鸡尾酒", "莫吉托", "Mojito", "特调", "调酒", "便利店调酒",
    "兑雪碧", "兑可乐", "兑果汁", "兑苏打水",
    "梅酒", "青梅酒", "柚子酒", "桃子酒", "荔枝酒", "米酒", "醪糟", "甜白", "百利甜", "利口酒",
    "果啤", "精酿", "西打", "桑格利亚",
    "100毫升", "100ml", "小瓶", "迷你瓶", "果味", "像饮料", "当饮料", "酒精饮料", "果汁感",
    "酸甜", "微甜", "甜甜的", "酒精冰淇淋", "轻饮酒", "轻饮", "轻社交", "小酌",
    "颜值", "包装", "种草", "悦己", "盒马",
]
_D8_LOWABV_EN = [
    "hard seltzer", "hard seltzers", "white claw", "white claws", "truly hard seltzer",
    "alcopop", "alcopops", "wine cooler", "wine coolers", "smirnoff ice", "smirnoff",
    "mikes hard", "mike's hard", "twisted tea", "four loko", "buzzball", "buzzballs", "high noon",
    "sweet drink", "sweet drinks", "fruity drink", "fruity drinks", "sugary drink", "sugary drinks",
    "flavored vodka", "flavored alcohol", "sweet alcohol", "sweet wine", "fruity", "sugary",
    "tastes like soda", "tastes like juice", "tastes like candy", "like soda", "like juice",
    "mixer", "mixers", "chaser", "low abv", "low-abv", "low alcohol", "light beer",
    "cocktail", "cocktails", "mixed drink", "mixed drinks", "cider", "sangria", "margarita",
    "mimosa", "spritzer", "mojito", "daiquiri", "pina colada", "jello shot", "jello shots", "spiked punch",
    "tipsy", "buzzed", "buzz",
]

_D9_ACAD_SLEEP_ZH = [
    "微醺学习法", "强爽学习法", "学习法", "学业压力", "学习压力", "升学压力", "考试焦虑", "学业",
    "高考", "高三", "中考", "初三", "考研", "备考", "考试", "期末", "期中", "模考",
    "刷题", "做题", "写作业", "作业", "晚自习", "自习", "复习", "成绩", "分数", "挂科",
    "论文", "毕设", "补课", "内卷", "竞赛", "升学", "考学",
    "失眠", "助眠", "入睡", "睡不着", "睡眠", "安眠", "安眠药", "褪黑素", "睡前", "倒头就睡", "熬夜", "通宵",
    "早C晚A", "早咖晚酒", "ADHD", "注意力", "专注", "集中精力", "脑雾", "提神", "灵感", "效率",
]
_D9_ACAD_SLEEP_EN = [
    "study stress", "studying", "exam", "exams", "final exam", "finals", "midterm", "midterms",
    "homework", "assignment", "assignments", "essay", "grades", "gpa", "schoolwork",
    "academic", "academic pressure", "school pressure", "school stress", "college stress",
    "test anxiety", "cramming", "adhd", "concentrate", "concentration", "brain fog",
    "insomnia", "help me sleep", "helps me sleep", "help sleep", "drink to sleep", "drinking to sleep",
    "using it to sleep", "fall asleep", "falling asleep", "sleep aid", "hard time sleeping", "trouble sleeping",
    "can't sleep", "couldn't sleep", "sleep better", "sleep reset", "nightcap", "melatonin",
    "managed to sleep", "poor sleep", "sleep quality", "rem sleep", "knock myself out",
]

_REBELLION_ONLY_ZH = [
    "叛逆", "叛逆期", "对抗权威", "好奇", "好奇心", "猎奇", "尝鲜", "刺激", "新鲜", "禁忌",
    "装大人", "装酷", "耍酷", "炫酷", "新奇", "长大", "消费主义", "营销", "卡通", "二次元",
]
_REBELLION_ONLY_EN = [
    "rebellion", "rebel", "rebellious", "defying", "defy", "forbidden", "forbidden fruit", "taboo",
    "curiosity", "curious", "experiment", "experimentation", "novelty", "thrill", "excitement",
    "sensation-seeking", "breaking rules", "break the rules", "rules", "autonomy", "independence",
    "boundary-pushing", "raiding", "hiding", "mystique", "stigma", "invincible", "first-time",
    "cool", "packaging", "marketing", "bitter taste",
]

# MODEL A: Pilot-Exact 7D Concept Space (1-to-1 conceptual match to run_svd_analysis.py)
CONCEPT_DIMS_PILOT_7D: List[Dict[str, Any]] = [
    {
        "id": "D1_Family_Festival",
        "short_label": "Family & Festival",
        "full_label": "Family & Festival Normalization",
        "zh_label": "家庭聚会/春节示范",
        "zh_terms": _D1_ZH,
        "en_terms": _D1_EN,
    },
    {
        "id": "D2_Social_Currency",
        "short_label": "Social/Business Currency",
        "full_label": "Social & Business Currency (Wine-Table & Face)",
        "zh_label": "酒桌应酬/面子权威",
        "zh_terms": _D2_ZH,
        "en_terms": _D2_EN,
    },
    {
        "id": "D3_Peer_Party",
        "short_label": "Peer & Party Culture",
        "full_label": "Peer Conformity & Party Culture",
        "zh_label": "同伴压力/聚会派对",
        "zh_terms": _D3_ZH,
        "en_terms": _D3_EN,
    },
    {
        "id": "D4_Rebellion_Curiosity",
        "short_label": "Rebellion, Curiosity & Novelty",
        "full_label": "Rebellion, Curiosity & Low-ABV Novelty (Pilot D4)",
        "zh_label": "叛逆好奇/微醺尝鲜",
        "zh_terms": sorted(set(_REBELLION_ONLY_ZH + _D8_LOWABV_ZH)),
        "en_terms": sorted(set(_REBELLION_ONLY_EN + _D8_LOWABV_EN)),
    },
    {
        "id": "D5_Stress_Coping",
        "short_label": "Stress & Emotional Coping",
        "full_label": "Stress, Academic Pressure & Emotional Coping (Pilot D5)",
        "zh_label": "学业压力/情绪解忧",
        "zh_terms": sorted(set(_D4_EMOTIONAL_ZH + _D9_ACAD_SLEEP_ZH)),
        "en_terms": sorted(set(_D4_EMOTIONAL_EN + _D9_ACAD_SLEEP_EN)),
    },
    {
        "id": "D6_Acute_Legal",
        "short_label": "Acute Harm & Legal Ban",
        "full_label": "Acute Harm & Legal Prohibition (Pilot D6)",
        "zh_label": "急性醉酒/法律禁售",
        "zh_terms": sorted(set(_D5_ACUTE_ZH + _D7_LAW_ZH)),
        "en_terms": sorted(set(_D5_ACUTE_EN + _D7_LAW_EN)),
    },
    {
        "id": "D7_Chronic_Brain_Risk",
        "short_label": "Chronic Health & Brain Risk",
        "full_label": "Chronic Long-Term Health, Brain & Addiction Risk",
        "zh_label": "慢性健康/大脑发育成瘾",
        "zh_terms": _D6_CHRONIC_ZH,
        "en_terms": _D6_CHRONIC_EN,
    },
]

# MODEL B: Upgraded 9D Youth-Discourse Concept Space (Clean Disentangled D1-D9)
CONCEPT_DIMS_UPGRADED_9D: List[Dict[str, Any]] = [
    {
        "id": "D1_Family_Festival",
        "short_label": "Family & Festival",
        "full_label": "Family & Festival Normalization",
        "zh_label": "家庭聚会/春节示范",
        "zh_terms": _D1_ZH,
        "en_terms": _D1_EN,
    },
    {
        "id": "D2_WineTable_Face",
        "short_label": "Wine-Table & Face",
        "full_label": "Wine-Table Coercion & Face Politics",
        "zh_label": "酒桌服从/面子权威",
        "zh_terms": _D2_ZH,
        "en_terms": _D2_EN,
    },
    {
        "id": "D3_Peer_Party",
        "short_label": "Peer & Party",
        "full_label": "Peer Pressure & Party Conformity",
        "zh_label": "同伴压力/聚会KTV",
        "zh_terms": _D3_ZH,
        "en_terms": _D3_EN,
    },
    {
        "id": "D4_Emotional_Escapism",
        "short_label": "Emotional Escapism",
        "full_label": "Stress Coping & Emotional Escapism",
        "zh_label": "情绪宣泄/借酒消愁",
        "zh_terms": _D4_EMOTIONAL_ZH,
        "en_terms": _D4_EMOTIONAL_EN,
    },
    {
        "id": "D5_Acute_Behavioral_Harm",
        "short_label": "Acute Behavioral Harm",
        "full_label": "Acute Behavioral & Safety Harm",
        "zh_label": "急性醉酒/宿醉事故",
        "zh_terms": _D5_ACUTE_ZH,
        "en_terms": _D5_ACUTE_EN,
    },
    {
        "id": "D6_Chronic_Brain_Organ",
        "short_label": "Chronic Brain & Organ",
        "full_label": "Chronic Brain, Organ & Addiction Risk",
        "zh_label": "大脑发育/脏器成瘾",
        "zh_terms": _D6_CHRONIC_ZH,
        "en_terms": _D6_CHRONIC_EN,
    },
    {
        "id": "D7_Law_Regulation_Access",
        "short_label": "Law & Retail Access",
        "full_label": "Law, Regulation & Retail Access",
        "zh_label": "法律禁售/便利店监管",
        "zh_terms": _D7_LAW_ZH,
        "en_terms": _D7_LAW_EN,
    },
    {
        "id": "D8_LowABV_Sweet_Tipsy",
        "short_label": "Low-ABV Sweet Tipsy",
        "full_label": "Low-ABV Sweet 'Tipsy' & Beverage-ization",
        "zh_label": "微醺果酒/小甜酒饮料化",
        "zh_terms": _D8_LOWABV_ZH,
        "en_terms": _D8_LOWABV_EN,
    },
    {
        "id": "D9_Academic_Cognitive_Sleep",
        "short_label": "Academic & Sleep Coping",
        "full_label": "Academic, Cognitive & Sleep Self-Medication",
        "zh_label": "高考学习/助眠早C晚A",
        "zh_terms": _D9_ACAD_SLEEP_ZH,
        "en_terms": _D9_ACAD_SLEEP_EN,
    },
]


# =============================================================================
# 3. CORE TOKENIZER, CONCEPT EXTRACTOR & LINEAR ALGEBRA HELPERS
# =============================================================================

class PureMFMChineseTokenizer:
    """
    100% deterministic Maximal Forward Matching (MFM) Chinese domain tokenizer
    using pure Python stdlib (no jieba). Handles mixed CJK + ASCII compounds
    such as 早C晚A, RIO, KTV, 100ml, ADHD.
    """

    def __init__(self, lexicon: Sequence[str], stopwords: set[str], ascii_keep: set[str]):
        self.engine = "pure_python_mfm_expanded_domain_lexicon"
        self.lexicon_lower = {w.lower(): w for w in lexicon}
        self.max_len = max(len(w) for w in lexicon)
        self.stopwords = stopwords
        self.ascii_keep = {w.upper() for w in ascii_keep}
        # Canonical surface normalization map (merge orthographic variants)
        self.canon = {
            "100ml": "100毫升",
            "早c晚a": "早C晚A",
            "rio": "RIO",
            "ktv": "KTV",
            "icu": "ICU",
            "adhd": "ADHD",
            "mojito": "莫吉托",
            "diy": "DIY",
        }

    def tokenize(self, text: str) -> List[str]:
        tokens: List[str] = []
        low = text.lower()
        n = len(text)
        i = 0
        while i < n:
            matched_canon = None
            matched_len = 0
            upper = min(self.max_len, n - i)
            for length in range(upper, 1, -1):
                cand_low = low[i : i + length]
                if cand_low in self.lexicon_lower:
                    raw = self.lexicon_lower[cand_low]
                    matched_canon = self.canon.get(cand_low, raw)
                    matched_len = length
                    break
            if matched_canon is not None:
                if matched_canon not in self.stopwords:
                    tokens.append(matched_canon)
                i += matched_len
            else:
                # Capture ASCII acronyms (KTV, RIO, ADHD, 100ML, etc.)
                m = re.match(r"(?:100ml|[A-Za-z][A-Za-z0-9]{1,8})", low[i:])
                if m:
                    tok_low = m.group(0)
                    tok_up = tok_low.upper()
                    if tok_up in self.ascii_keep:
                        tok_out = self.canon.get(tok_low, tok_up)
                        if tok_out not in self.stopwords:
                            tokens.append(tok_out)
                    i += len(tok_low)
                else:
                    i += 1
        return tokens


def compile_concept_patterns(dims: Sequence[Dict[str, Any]]) -> Tuple[List[re.Pattern], List[re.Pattern]]:
    zh_pats, en_pats = [], []
    for d in dims:
        zh_sorted = sorted(set(d["zh_terms"]), key=len, reverse=True)
        en_sorted = sorted(set(d["en_terms"]), key=len, reverse=True)
        zh_pats.append(re.compile("|".join(re.escape(t) for t in zh_sorted), re.IGNORECASE))
        en_pats.append(
            re.compile(r"\b(?:" + "|".join(re.escape(t.lower()) for t in en_sorted) + r")\b", re.IGNORECASE)
        )
    return zh_pats, en_pats


_EN_FALSE_ALCOHOLIC_RE = re.compile(
    r"\b(?:non[- ]?alcoholic(?:\s+(?:drink|drinks|beverage|beverages|beer|beers|wine|cider|cocktails?|bitters|version|versions))?"
    r"|alcoholic\s+(?:drink|drinks|beverage|beverages|beer|beers|wine|cider|spirits?|version|versions|content|stuff))\b",
    re.IGNORECASE,
)


def extract_concept_matrices(
    docs: Sequence[Dict[str, str]], dims: Sequence[Dict[str, Any]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build concept count matrix C, sublinear TF-IDF L2-normalized matrix X,
    L1 proportion matrix P, and IDF vector across docs.
    """
    zh_pats, en_pats = compile_concept_patterns(dims)
    n_docs = len(docs)
    n_dim = len(dims)
    C = np.zeros((n_docs, n_dim), dtype=np.float64)

    for i, doc in enumerate(docs):
        txt = doc["analysis_text"]
        if doc["language"] == "zh":
            pats = zh_pats
        else:
            # Prevent "non-alcoholic" / "alcoholic drinks" from false-triggering clinical "alcoholic"
            txt = _EN_FALSE_ALCOHOLIC_RE.sub(" ", txt)
            pats = en_pats
        for j, pat in enumerate(pats):
            C[i, j] = len(pat.findall(txt))

    C_tf = np.where(C > 0, 1.0 + np.log(np.maximum(C, 1.0)), 0.0)
    df = np.sum(C > 0, axis=0)
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    X_unnorm = C_tf * idf[None, :]

    norms = np.linalg.norm(X_unnorm, axis=1)
    norms_safe = np.where(norms > 0.0, norms, 1.0)
    X = X_unnorm / norms_safe[:, None]

    sums = C.sum(axis=1)
    sums_safe = np.where(sums > 0.0, sums, 1.0)
    P = C / sums_safe[:, None]
    return C, X, P, idf


def safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(a, b) / (na * nb)))))


def angle_deg(cos_val: float) -> float:
    return float(math.degrees(math.acos(max(-1.0, min(1.0, cos_val)))))


def orient_svd_signs(U: np.ndarray, Vt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    U_out = U.copy()
    Vt_out = Vt.copy()
    for k in range(U_out.shape[1]):
        idx = int(np.argmax(np.abs(U_out[:, k])))
        if U_out[idx, k] < 0:
            U_out[:, k] *= -1.0
            Vt_out[k, :] *= -1.0
    return U_out, Vt_out


# =============================================================================
# 4. VECTORIZED EXACT NON-PARAMETRIC INFERENCE (PURE NUMPY + LOG-SPACE MCNEMAR)
# =============================================================================

def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def vectorized_two_group_inference(
    X_a: np.ndarray,
    X_b: np.ndarray,
    n_perm: int,
    n_boot: int,
    rng: np.random.Generator,
    include_centroid_test: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    Simultaneously computes for all D columns of X_a (n_a x D) vs X_b (n_b x D):
      - Means, SDs, diff (a - b), Cohen's d, Hedges' g
      - Exact vectorized 10,000-permutation two-sided p-values + Holm-Bonferroni p-values
      - Exact vectorized 5,000-resample bootstrap 95% CIs for mean_a, mean_b, diff
      - Exact 10,000-permutation centroid angular & Euclidean separation test (free via same BLAS matmul!)
    """
    if X_a.ndim == 1:
        X_a = X_a[:, None]
        X_b = X_b[:, None]
    n_a, D = X_a.shape
    n_b = X_b.shape[0]
    N = n_a + n_b

    mean_a = X_a.mean(axis=0)
    mean_b = X_b.mean(axis=0)
    sd_a = X_a.std(axis=0, ddof=1) if n_a > 1 else np.zeros(D)
    sd_b = X_b.std(axis=0, ddof=1) if n_b > 1 else np.zeros(D)
    obs_diff = mean_a - mean_b

    # Pooled SD -> Cohen's d & Hedges' g
    var_a = np.var(X_a, axis=0, ddof=1) if n_a > 1 else np.zeros(D)
    var_b = np.var(X_b, axis=0, ddof=1) if n_b > 1 else np.zeros(D)
    sp = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / max(1, N - 2))
    cohens_d = np.where(sp > 0, obs_diff / sp, 0.0)
    j_corr = 1.0 - 3.0 / max(1.0, 4.0 * N - 9.0)
    hedges_g = cohens_d * j_corr

    # Centroid separation observed statistics
    obs_cos = safe_cosine(mean_a, mean_b)
    obs_ang = angle_deg(obs_cos)
    obs_euclid = float(np.linalg.norm(obs_diff))

    # Vectorized permutation draws via BLAS matrix multiplication
    X_pool = np.vstack([X_a, X_b])
    S_tot = X_pool.sum(axis=0)
    base_mask = np.zeros(N, dtype=np.float64)
    base_mask[:n_a] = 1.0

    exceed_col = np.zeros(D, dtype=np.int64)
    exceed_ang = 0
    exceed_euclid = 0
    batch = 500
    done = 0
    while done < n_perm:
        m = min(batch, n_perm - done)
        M = rng.permuted(np.broadcast_to(base_mask, (m, N)).copy(), axis=1)
        SA = M @ X_pool  # (m, D)
        MA = SA / n_a
        MB = (S_tot[None, :] - SA) / n_b
        diffs = MA - MB
        exceed_col += np.sum(np.abs(diffs) >= np.abs(obs_diff)[None, :] - 1e-12, axis=0)

        if include_centroid_test and D >= 2:
            na_norm = np.linalg.norm(MA, axis=1)
            nb_norm = np.linalg.norm(MB, axis=1)
            denom = na_norm * nb_norm
            dots = np.sum(MA * MB, axis=1)
            cos_p = np.where(denom > 0, np.clip(dots / np.where(denom > 0, denom, 1.0), -1.0, 1.0), 0.0)
            ang_p = np.degrees(np.arccos(cos_p))
            exceed_ang += int(np.sum(ang_p >= obs_ang - 1e-12))
            euc_p = np.linalg.norm(diffs, axis=1)
            exceed_euclid += int(np.sum(euc_p >= obs_euclid - 1e-12))
        done += m

    p_raw = ((exceed_col + 1.0) / (n_perm + 1.0)).tolist()
    p_holm = holm_bonferroni(p_raw) if D > 1 else p_raw

    # Vectorized bootstrap 95% CIs
    b_means_a = np.empty((n_boot, D), dtype=np.float64)
    b_means_b = np.empty((n_boot, D), dtype=np.float64)
    b_batch = 250
    for start in range(0, n_boot, b_batch):
        end = min(start + b_batch, n_boot)
        k = end - start
        ia = rng.integers(0, n_a, size=(k, n_a))
        ib = rng.integers(0, n_b, size=(k, n_b))
        b_means_a[start:end] = X_a[ia].mean(axis=1)
        b_means_b[start:end] = X_b[ib].mean(axis=1)

    b_diffs = b_means_a - b_means_b
    a_lo, a_hi = np.quantile(b_means_a, [0.025, 0.975], axis=0)
    b_lo, b_hi = np.quantile(b_means_b, [0.025, 0.975], axis=0)
    d_lo, d_hi = np.quantile(b_diffs, [0.025, 0.975], axis=0)

    col_results = []
    for j in range(D):
        col_results.append({
            "mean_a": float(mean_a[j]),
            "sd_a": float(sd_a[j]),
            "a_ci95": [float(a_lo[j]), float(a_hi[j])],
            "mean_b": float(mean_b[j]),
            "sd_b": float(sd_b[j]),
            "b_ci95": [float(b_lo[j]), float(b_hi[j])],
            "diff_a_minus_b": float(obs_diff[j]),
            "diff_ci95": [float(d_lo[j]), float(d_hi[j])],
            "cohens_d": float(cohens_d[j]),
            "hedges_g": float(hedges_g[j]),
            "p_value_two_sided": float(p_raw[j]),
            "p_value_holm": float(p_holm[j]),
        })

    centroid_summary = {
        "n_a": int(n_a),
        "n_b": int(n_b),
        "cosine_similarity": obs_cos,
        "angular_distance_deg": obs_ang,
        "euclidean_distance": obs_euclid,
        "p_value_angle_separation": float((exceed_ang + 1) / (n_perm + 1)) if include_centroid_test else None,
        "p_value_euclidean_separation": float((exceed_euclid + 1) / (n_perm + 1)) if include_centroid_test else None,
    }
    return col_results, centroid_summary


def paired_signflip_test(
    x: np.ndarray, y: np.ndarray, n_perm: int, n_boot: int, rng: np.random.Generator
) -> Dict[str, Any]:
    """Vectorized exact paired two-sided sign-flip permutation test + bootstrap 95% CI."""
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = len(d)
    if n == 0:
        return {"n_docs": 0, "mean_x": 0.0, "mean_y": 0.0, "mean_diff_x_minus_y": 0.0, "p_value_two_sided": 1.0}
    obs = float(np.mean(d))
    exceed = 0
    batch = 1000
    done = 0
    while done < n_perm:
        m = min(batch, n_perm - done)
        signs = rng.integers(0, 2, size=(m, n), dtype=np.int8) * 2.0 - 1.0
        p_means = (signs @ d) / n
        exceed += int(np.sum(np.abs(p_means) >= abs(obs) - 1e-12))
        done += m
    p_val = float((exceed + 1) / (n_perm + 1))

    # Bootstrap CI on paired diff
    b_means = np.empty(n_boot, dtype=np.float64)
    b_batch = 500
    for start in range(0, n_boot, b_batch):
        end = min(start + b_batch, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        b_means[start:end] = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(b_means, [0.025, 0.975])
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    dz = obs / sd_d if sd_d > 0 else 0.0
    return {
        "n_docs": int(n),
        "mean_x": float(np.mean(x)),
        "mean_y": float(np.mean(y)),
        "mean_diff_x_minus_y": obs,
        "ci95": [float(ci_lo), float(ci_hi)],
        "cohens_dz": float(dz),
        "p_value_two_sided": p_val,
    }


def exact_mcnemar_logspace(a_present: np.ndarray, b_present: np.ndarray) -> Dict[str, Any]:
    """
    Overflow-safe exact two-sided McNemar test using log-gamma binomial probabilities.
    Works accurately even when discordant count k_disc > 1,000.
    """
    a = np.asarray(a_present, dtype=bool)
    b = np.asarray(b_present, dtype=bool)
    n = int(len(a))
    if n == 0:
        return {"n_docs": 0, "mcnemar_exact_p_two_sided": 1.0}
    n10 = int(np.sum(a & (~b)))  # Acute only
    n01 = int(np.sum((~a) & b))  # Chronic only
    n11 = int(np.sum(a & b))     # Both
    n00 = int(np.sum((~a) & (~b)))  # Neither
    k_disc = n10 + n01
    if k_disc == 0:
        p_exact = 1.0
    else:
        m = min(n10, n01)
        log_half_k = -k_disc * math.log(2.0)
        lgamma_k1 = math.lgamma(k_disc + 1)
        log_terms = [
            lgamma_k1 - math.lgamma(i + 1) - math.lgamma(k_disc - i + 1) + log_half_k
            for i in range(m + 1)
        ]
        max_lt = max(log_terms)
        tail = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
        p_exact = float(min(1.0, 2.0 * tail))

    prev_a = float(np.mean(a))
    prev_b = float(np.mean(b))
    # Continuity-corrected chi2 for reference alongside exact p
    chi2_cc = ((abs(n10 - n01) - 1.0) ** 2 / k_disc) if k_disc > 0 else 0.0
    return {
        "n_docs": n,
        "a_prevalence_pct": prev_a * 100.0,
        "b_prevalence_pct": prev_b * 100.0,
        "neither_pct": float(n00 / n * 100.0),
        "both_pct": float(n11 / n * 100.0),
        "diff_prevalence_pp": (prev_a - prev_b) * 100.0,
        "ratio_a_over_b": float(prev_a / max(prev_b, 1e-9)),
        "n_a_only": n10,
        "n_b_only": n01,
        "n_both": n11,
        "n_neither": n00,
        "mcnemar_chi2_cc": float(chi2_cc),
        "mcnemar_exact_p_two_sided": p_exact,
    }


def omnibus_permutation_anova(
    X: np.ndarray, group_labels: Sequence[str], n_perm: int, rng: np.random.Generator
) -> List[Dict[str, Any]]:
    """
    Exact vectorized K-group omnibus permutation F-test across all D columns of X.
    Uses exact monotonic between-group sum of squares (SSB) + reports standard F & eta^2.
    """
    unique_groups = sorted(set(group_labels))
    K = len(unique_groups)
    g_to_idx = {g: i for i, g in enumerate(unique_groups)}
    g_arr = np.array([g_to_idx[g] for g in group_labels], dtype=np.int64)
    N, D = X.shape
    counts = np.array([np.sum(g_arr == k) for k in range(K)], dtype=np.float64)

    grand_mean = X.mean(axis=0)
    sst = np.sum((X - grand_mean[None, :]) ** 2, axis=0)
    ssb_obs = np.zeros(D, dtype=np.float64)
    for k in range(K):
        mk = X[g_arr == k].mean(axis=0)
        ssb_obs += counts[k] * (mk - grand_mean) ** 2
    ssw_obs = np.maximum(sst - ssb_obs, 1e-15)
    f_obs = (ssb_obs / max(1, K - 1)) / (ssw_obs / max(1, N - K))
    eta2_obs = np.where(sst > 0, ssb_obs / sst, 0.0)

    # Exact SSB permutation: SSB_perm = sum_k (S_k^2 / n_k) - S_tot^2 / N
    # Notice sum_k (S_k^2 / n_k) is strictly monotonic with F_obs!
    S_tot = X.sum(axis=0)
    obs_stat = ssb_obs + (S_tot ** 2) / N
    exceed = np.zeros(D, dtype=np.int64)

    # Build slice boundaries for fast vectorized group sums after permuting row indices
    bounds = np.cumsum(counts.astype(np.int64))
    starts = np.concatenate([[0], bounds[:-1]])
    for _ in range(n_perm):
        perm_idx = rng.permutation(N)
        Xp = X[perm_idx]
        stat = np.zeros(D, dtype=np.float64)
        for k in range(K):
            sk = Xp[starts[k] : bounds[k]].sum(axis=0)
            stat += (sk ** 2) / counts[k]
        exceed += (stat >= obs_stat - 1e-12)

    p_raw = ((exceed + 1.0) / (n_perm + 1.0)).tolist()
    p_holm = holm_bonferroni(p_raw)
    return [
        {
            "f_stat": float(f_obs[j]),
            "eta_squared": float(eta2_obs[j]),
            "p_value_perm": float(p_raw[j]),
            "p_value_holm": float(p_holm[j]),
        }
        for j in range(D)
    ]


# =============================================================================
# 5. DATA LOADING WITH ANTI-LEAKAGE TEXT POLICY
# =============================================================================

def load_corpus_csv(path: Path) -> List[Dict[str, str]]:
    """
    Load classified/clean/relevant CSV with UTF-8 BOM handling and anti-leakage text policy:
      - Standalone single-author posts (Xiaohongshu, 145 unique titles) -> title_clean + text_clean
      - Search cards (query strings in title_clean) & shared-thread replies (Zhihu/Reddit) -> text_clean ONLY
    """
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            plat = (r.get("platform") or "").strip()
            title = (r.get("title_clean") or "").strip()
            text = (r.get("text_clean") or "").strip()
            analysis_text = f"{title} {text}".strip() if plat == "Xiaohongshu" else text
            rows.append({
                "doc_id": (r.get("merged_doc_id") or "").strip(),
                "language": (r.get("language") or "").strip().lower(),
                "platform": plat,
                "query_cluster": (r.get("query_cluster") or "").strip(),
                "is_search_card": (r.get("is_search_card") or "").strip().lower(),
                "content_type": (r.get("content_type") or "").strip(),
                "age_focus": (r.get("age_focus") or "").strip(),
                "primary_theme": (r.get("primary_theme") or "").strip(),
                "stance": (r.get("stance") or "").strip(),
                "risk_awareness": (r.get("risk_awareness") or "").strip(),
                "title_clean": title,
                "text_clean": text,
                "analysis_text": analysis_text,
            })
    return rows


def load_pilot_csv(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            txt = (r.get("text_excerpt") or "").strip()
            if txt.startswith("[TEMPLATE EXAMPLE") or txt.startswith("【模板示例"):
                continue
            title = (r.get("title_or_context") or "").strip()
            rows.append({
                "doc_id": (r.get("doc_id") or "").strip(),
                "language": (r.get("language") or "").strip().lower(),
                "platform": (r.get("platform") or "").strip(),
                "query_cluster": "pilot",
                "is_search_card": "false",
                "content_type": "pilot_verified",
                "age_focus": "pilot",
                "primary_theme": "pilot",
                "stance": "pilot",
                "risk_awareness": "pilot",
                "title_clean": title,
                "text_clean": txt,
                "analysis_text": f"{title} {txt}".strip(),
            })
    return rows


# =============================================================================
# 6. TASK 1: NATIVE CHINESE TERM-DOCUMENT TF-IDF + TRUNCATED SVD
# =============================================================================

def run_native_zh_svd(zh_docs: Sequence[Dict[str, str]], rng: np.random.Generator) -> Dict[str, Any]:
    tokenizer = PureMFMChineseTokenizer(ZH_DOMAIN_LEXICON, ZH_STOPWORDS, ZH_ASCII_KEEP)
    token_lists = [tokenizer.tokenize(d["analysis_text"]) for d in zh_docs]
    n_zh = len(zh_docs)

    df_counter: Counter = Counter()
    for toks in token_lists:
        for t in set(toks):
            df_counter[t] += 1

    # Retain substantive terms occurring in >= 3 documents (clean noise floor at N=1,370)
    min_df = 3
    vocab = sorted([t for t, df in df_counter.items() if df >= min_df])
    term_to_idx = {t: i for i, t in enumerate(vocab)}
    V = len(vocab)

    M_raw = np.zeros((V, n_zh), dtype=np.float64)
    for j, toks in enumerate(token_lists):
        counts = Counter(toks)
        for t, c in counts.items():
            if t in term_to_idx:
                M_raw[term_to_idx[t], j] = 1.0 + math.log(c)

    df_vec = np.array([df_counter[t] for t in vocab], dtype=np.float64)
    idf_zh = np.log((1.0 + n_zh) / (1.0 + df_vec)) + 1.0
    M_tfidf = M_raw * idf_zh[:, None]

    col_norms = np.linalg.norm(M_tfidf, axis=0)
    zero_token_docs = int(np.sum(col_norms == 0.0))
    col_norms_safe = np.where(col_norms > 0.0, col_norms, 1.0)
    M_tfidf = M_tfidf / col_norms_safe[None, :]

    U, S, Vt = np.linalg.svd(M_tfidf, full_matrices=False)
    U, Vt = orient_svd_signs(U, Vt)

    # Orient SV2 so Low-ABV/Lifestyle terms (微醺, 果酒, 小甜酒, 鸡尾酒) load positively
    lowabv_probe = [term_to_idx[w] for w in ("微醺", "果酒", "小甜酒", "鸡尾酒", "气泡水") if w in term_to_idx]
    if lowabv_probe and float(np.sum(U[lowabv_probe, 1])) < 0:
        U[:, 1] *= -1.0
        Vt[1, :] *= -1.0

    total_energy = float(np.sum(S ** 2))
    var_ratio = (S ** 2) / total_energy
    cum_var = np.cumsum(var_ratio)

    # Document coordinates in 3D SVD space: V_k * Sigma_k (standard LSA coordinates)
    doc_coords = (Vt[:3, :].T) * S[:3][None, :]  # (n_zh, 3)

    # Top components SV1..SV6
    top_components = []
    for k in range(min(6, U.shape[1])):
        u_col = U[:, k]
        pos_idx = np.argsort(u_col)[::-1][:15]
        neg_idx = np.argsort(u_col)[:15]
        v_row = Vt[k, :]
        top_doc_pos = np.argsort(v_row)[::-1][:5]
        top_doc_neg = np.argsort(v_row)[:5]
        top_components.append({
            "component": k + 1,
            "singular_value": float(S[k]),
            "explained_variance_ratio": float(var_ratio[k]),
            "cumulative_variance_ratio": float(cum_var[k]),
            "top_positive_terms": [
                {"term": vocab[i], "loading": float(u_col[i]), "df": int(df_counter[vocab[i]])}
                for i in pos_idx if u_col[i] > 0.01
            ],
            "top_negative_terms": [
                {"term": vocab[i], "loading": float(u_col[i]), "df": int(df_counter[vocab[i]])}
                for i in neg_idx if u_col[i] < -0.01
            ],
            "top_positive_docs": [
                {
                    "doc_id": zh_docs[i]["doc_id"],
                    "platform": zh_docs[i]["platform"],
                    "query_cluster": zh_docs[i]["query_cluster"],
                    "primary_theme": zh_docs[i]["primary_theme"],
                    "loading": float(v_row[i]),
                    "coord_sv": float(v_row[i] * S[k]),
                    "snippet": zh_docs[i]["analysis_text"][:90],
                }
                for i in top_doc_pos
            ],
            "top_negative_docs": [
                {
                    "doc_id": zh_docs[i]["doc_id"],
                    "platform": zh_docs[i]["platform"],
                    "query_cluster": zh_docs[i]["query_cluster"],
                    "primary_theme": zh_docs[i]["primary_theme"],
                    "loading": float(v_row[i]),
                    "coord_sv": float(v_row[i] * S[k]),
                    "snippet": zh_docs[i]["analysis_text"][:90],
                }
                for i in top_doc_neg
            ],
        })

    # Helper to summarize grouped 2D/3D SVD coordinates
    def group_centroids(key: str) -> Dict[str, Any]:
        groups: Dict[str, List[int]] = defaultdict(list)
        for i, d in enumerate(zh_docs):
            groups[d[key]].append(i)
        out = {}
        for g in sorted(groups.keys()):
            idx = groups[g]
            pts = doc_coords[idx]
            out[g] = {
                "n": len(idx),
                "SV1_mean": float(pts[:, 0].mean()),
                "SV1_sd": float(pts[:, 0].std(ddof=1)) if len(idx) > 1 else 0.0,
                "SV2_mean": float(pts[:, 1].mean()),
                "SV2_sd": float(pts[:, 1].std(ddof=1)) if len(idx) > 1 else 0.0,
                "SV3_mean": float(pts[:, 2].mean()),
                "SV3_sd": float(pts[:, 2].std(ddof=1)) if len(idx) > 1 else 0.0,
            }
        return out

    platform_centroids = group_centroids("platform")
    cluster_centroids = group_centroids("query_cluster")
    theme_centroids = group_centroids("primary_theme")

    # Formal permutation test: Xiaohongshu vs Zhihu along SV1, SV2, SV3 (and 2D/3D separation)
    xhs_idx = [i for i, d in enumerate(zh_docs) if d["platform"] == "Xiaohongshu"]
    zhihu_idx = [i for i, d in enumerate(zh_docs) if d["platform"] == "Zhihu"]
    plat_sv_tests, plat_sv_centroid = vectorized_two_group_inference(
        doc_coords[xhs_idx], doc_coords[zhihu_idx], N_PERM, N_BOOT, rng, include_centroid_test=True
    )
    platform_svd_permutation_test = {
        "comparison": "Xiaohongshu (a) vs Zhihu (b)",
        "axes": {
            f"SV{k+1}": plat_sv_tests[k] for k in range(3)
        },
        "centroid_3d_separation": plat_sv_centroid,
    }
    # Also 2D centroid separation explicitly on (SV1, SV2)
    _, plat_sv2d_centroid = vectorized_two_group_inference(
        doc_coords[xhs_idx, :2], doc_coords[zhihu_idx, :2], N_PERM, N_BOOT, rng, include_centroid_test=True
    )
    platform_svd_permutation_test["centroid_2d_separation"] = plat_sv2d_centroid

    # SVD Semantic Term-Space Risk Suppression across k in {4, 6, 8, 10, 15, 20}
    def term_space_risk_at_k(k_rank: int) -> Dict[str, Any]:
        k_use = min(k_rank, len(S))
        emb = U[:, :k_use] * S[:k_use][None, :]

        def seed_centroid(seeds: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
            present = [w for w in seeds if w in term_to_idx]
            vecs = np.array([emb[term_to_idx[w]] for w in present], dtype=np.float64)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            vecs = vecs / norms
            return vecs.mean(axis=0), present

        c_ev, ev_p = seed_centroid(ZH_SVD_EVERYDAY_SEEDS)
        c_ac_pure, ac_pure_p = seed_centroid(ZH_SVD_ACUTE_PURE_SEEDS)
        c_ac_leg, ac_leg_p = seed_centroid(ZH_SVD_ACUTE_LEGAL_SEEDS)
        c_ch, ch_p = seed_centroid(ZH_SVD_CHRONIC_SEEDS)

        cos_ev_ac_pure = safe_cosine(c_ev, c_ac_pure)
        cos_ev_ac_leg = safe_cosine(c_ev, c_ac_leg)
        cos_ev_ch = safe_cosine(c_ev, c_ch)
        cos_ac_pure_ch = safe_cosine(c_ac_pure, c_ch)
        cos_ac_leg_ch = safe_cosine(c_ac_leg, c_ch)

        res = {
            "rank_k": k_use,
            "variance_retained": float(cum_var[k_use - 1]),
            "n_everyday_seeds": len(ev_p),
            "n_acute_pure_seeds": len(ac_pure_p),
            "n_acute_legal_seeds": len(ac_leg_p),
            "n_chronic_seeds": len(ch_p),
            "cos_everyday_with_acute_pure": cos_ev_ac_pure,
            "angle_everyday_acute_pure_deg": angle_deg(cos_ev_ac_pure),
            "cos_everyday_with_acute_legal": cos_ev_ac_leg,
            "angle_everyday_acute_legal_deg": angle_deg(cos_ev_ac_leg),
            "cos_everyday_with_chronic": cos_ev_ch,
            "angle_everyday_chronic_deg": angle_deg(cos_ev_ch),
            "delta_cos_acute_pure_minus_chronic": float(cos_ev_ac_pure - cos_ev_ch),
            "delta_deg_chronic_minus_acute_pure": float(angle_deg(cos_ev_ch) - angle_deg(cos_ev_ac_pure)),
            "delta_cos_acute_legal_minus_chronic": float(cos_ev_ac_leg - cos_ev_ch),
            "delta_deg_chronic_minus_acute_legal": float(angle_deg(cos_ev_ch) - angle_deg(cos_ev_ac_leg)),
            "cos_acute_pure_with_chronic": cos_ac_pure_ch,
            "angle_acute_pure_chronic_deg": angle_deg(cos_ac_pure_ch),
            "cos_acute_legal_with_chronic": cos_ac_leg_ch,
            "angle_acute_legal_chronic_deg": angle_deg(cos_ac_leg_ch),
        }

        if k_rank == 8:
            sub_res = {}
            for sub_name, sub_seeds in ZH_SVD_SUBCONTEXT_SEEDS.items():
                c_sub, sub_p = seed_centroid(sub_seeds)
                ca = safe_cosine(c_sub, c_ac_pure)
                cal = safe_cosine(c_sub, c_ac_leg)
                cc = safe_cosine(c_sub, c_ch)
                sub_res[sub_name] = {
                    "n_seeds_present": len(sub_p),
                    "cos_with_acute_pure": ca,
                    "angle_acute_pure_deg": angle_deg(ca),
                    "cos_with_acute_legal": cal,
                    "cos_with_chronic": cc,
                    "angle_chronic_deg": angle_deg(cc),
                    "delta_cos_acute_pure_minus_chronic": float(ca - cc),
                }
            res["subcontext_breakdown_k8"] = sub_res
        return res

    risk_sensitivity = [term_space_risk_at_k(k) for k in (4, 6, 8, 10, 15, 20)]

    # Compact per-doc coordinates for plotting
    plot_coords = [
        {
            "id": zh_docs[i]["doc_id"],
            "plat": zh_docs[i]["platform"],
            "qc": zh_docs[i]["query_cluster"],
            "th": zh_docs[i]["primary_theme"],
            "sv1": round(float(doc_coords[i, 0]), 5),
            "sv2": round(float(doc_coords[i, 1]), 5),
            "sv3": round(float(doc_coords[i, 2]), 5),
        }
        for i in range(n_zh)
    ]

    return {
        "tokenizer_engine": tokenizer.engine,
        "text_policy": "Zhihu: text_clean only (prevents query-card/question leakage); Xiaohongshu: title_clean + text_clean (145 unique author titles)",
        "n_docs": n_zh,
        "min_df": min_df,
        "vocab_size": V,
        "zero_token_docs": zero_token_docs,
        "mean_tokens_per_doc": float(np.mean([len(t) for t in token_lists])),
        "median_tokens_per_doc": float(np.median([len(t) for t in token_lists])),
        "top20_singular_values": [float(s) for s in S[:20]],
        "top20_explained_variance_ratio": [float(v) for v in var_ratio[:20]],
        "top20_cumulative_variance_ratio": [float(c) for c in cum_var[:20]],
        "cumulative_variance_milestones": {
            f"k={k}": float(cum_var[k - 1]) for k in (2, 3, 5, 8, 10, 15, 20) if k <= len(cum_var)
        },
        "top_components": top_components,
        "grouped_centroids": {
            "by_platform": platform_centroids,
            "by_query_cluster": cluster_centroids,
            "by_primary_theme": theme_centroids,
        },
        "platform_svd_permutation_test": platform_svd_permutation_test,
        "term_space_risk_suppression_sensitivity": risk_sensitivity,
        "plot_docs_2d_3d": plot_coords,
    }


# =============================================================================
# 7. TASK 2 & 3: UNIFIED CONCEPT-SPACE MODEL RUNNER (BOTH 7D & 9D, ANY PANEL)
# =============================================================================

def analyze_concept_space(
    docs: Sequence[Dict[str, str]],
    dims: Sequence[Dict[str, Any]],
    model_name: str,
    rng: np.random.Generator,
    export_plot_coords: bool = False,
) -> Dict[str, Any]:
    C, X, P, idf = extract_concept_matrices(docs, dims)
    n_total, D = X.shape
    zh_mask = np.array([d["language"] == "zh" for d in docs])
    en_mask = ~zh_mask
    n_zh = int(np.sum(zh_mask))
    n_en = int(np.sum(en_mask))

    X_zh, X_en = X[zh_mask], X[en_mask]
    C_zh, C_en = C[zh_mask], C[en_mask]
    P_zh, P_en = P[zh_mask], P[en_mask]

    zh_active = C_zh.sum(axis=1) > 0
    en_active = C_en.sum(axis=1) > 0

    # Primary all-doc inference (10,000 perms + Holm-Bonferroni + 5,000 bootstraps)
    dim_inf, centroid_inf = vectorized_two_group_inference(
        X_zh, X_en, N_PERM, N_BOOT, rng, include_centroid_test=True
    )

    # Active-doc-only sensitivity inference (restricting to docs with >=1 concept hit)
    act_inf, act_centroid = vectorized_two_group_inference(
        X_zh[zh_active], X_en[en_active], N_PERM, N_BOOT, rng, include_centroid_test=True
    )

    dimension_tests = []
    for j, dim in enumerate(dims):
        dimension_tests.append({
            "index": j + 1,
            "id": dim["id"],
            "short_label": dim["short_label"],
            "full_label": dim["full_label"],
            "zh_label": dim["zh_label"],
            "idf_weight": float(idf[j]),
            "zh_prevalence_pct": float(np.mean(C_zh[:, j] > 0) * 100.0),
            "en_prevalence_pct": float(np.mean(C_en[:, j] > 0) * 100.0),
            "zh_mean_share_pct": float(np.mean(P_zh[:, j]) * 100.0),
            "en_mean_share_pct": float(np.mean(P_en[:, j]) * 100.0),
            **dim_inf[j],
            "active_only_mean_zh": act_inf[j]["mean_a"],
            "active_only_mean_en": act_inf[j]["mean_b"],
            "active_only_cohens_d": act_inf[j]["cohens_d"],
            "active_only_p_holm": act_inf[j]["p_value_holm"],
        })

    # Composite indices
    composites_zh: Dict[str, np.ndarray] = {}
    composites_en: Dict[str, np.ndarray] = {}
    if model_name == "pilot_7d":
        composites_zh = {
            "cultural_normalization_index_D1_D2": X_zh[:, 0] + X_zh[:, 1],
            "peer_rebellion_index_D3_D4": X_zh[:, 2] + X_zh[:, 3],
            "cultural_orientation_D1D2_minus_D3D4": (X_zh[:, 0] + X_zh[:, 1]) - (X_zh[:, 2] + X_zh[:, 3]),
            "acute_minus_chronic_gap_D6_minus_D7": X_zh[:, 5] - X_zh[:, 6],
        }
        composites_en = {
            "cultural_normalization_index_D1_D2": X_en[:, 0] + X_en[:, 1],
            "peer_rebellion_index_D3_D4": X_en[:, 2] + X_en[:, 3],
            "cultural_orientation_D1D2_minus_D3D4": (X_en[:, 0] + X_en[:, 1]) - (X_en[:, 2] + X_en[:, 3]),
            "acute_minus_chronic_gap_D6_minus_D7": X_en[:, 5] - X_en[:, 6],
        }
    else:  # upgraded_9d
        composites_zh = {
            "cultural_normalization_index_D1_D2": X_zh[:, 0] + X_zh[:, 1],
            "youth_emerging_drivers_D8_D9": X_zh[:, 7] + X_zh[:, 8],
            "cultural_vs_peer_orientation_D1D2_minus_D3": (X_zh[:, 0] + X_zh[:, 1]) - X_zh[:, 2],
            "winetable_plus_youth_D2_D8_D9": X_zh[:, 1] + X_zh[:, 7] + X_zh[:, 8],
            "acute_minus_chronic_gap_D5_minus_D6": X_zh[:, 4] - X_zh[:, 5],
        }
        composites_en = {
            "cultural_normalization_index_D1_D2": X_en[:, 0] + X_en[:, 1],
            "youth_emerging_drivers_D8_D9": X_en[:, 7] + X_en[:, 8],
            "cultural_vs_peer_orientation_D1D2_minus_D3": (X_en[:, 0] + X_en[:, 1]) - X_en[:, 2],
            "winetable_plus_youth_D2_D8_D9": X_en[:, 1] + X_en[:, 7] + X_en[:, 8],
            "acute_minus_chronic_gap_D5_minus_D6": X_en[:, 4] - X_en[:, 5],
        }

    comp_names = list(composites_zh.keys())
    mat_comp_zh = np.column_stack([composites_zh[k] for k in comp_names])
    mat_comp_en = np.column_stack([composites_en[k] for k in comp_names])
    comp_res_list, _ = vectorized_two_group_inference(
        mat_comp_zh, mat_comp_en, N_PERM, N_BOOT, rng, include_centroid_test=False
    )
    composite_tests = {comp_names[i]: comp_res_list[i] for i in range(len(comp_names))}

    # Concept-space SVD (both uncentered & centered, mirroring run_svd_analysis.py)
    U_u, S_u, Vt_u = np.linalg.svd(X, full_matrices=False)
    U_u, Vt_u = orient_svd_signs(U_u, Vt_u)
    var_u = (S_u ** 2) / float(np.sum(S_u ** 2))
    cum_u = np.cumsum(var_u)

    X_c = X - X.mean(axis=0, keepdims=True)
    U_c, S_c, Vt_c = np.linalg.svd(X_c, full_matrices=False)
    U_c, Vt_c = orient_svd_signs(U_c, Vt_c)
    # Orient PC1 so ZH centroid sits on the positive side for intuitive plotting
    coords_all = U_c[:, :3] * S_c[:3][None, :]
    if float(coords_all[zh_mask, 0].mean()) < float(coords_all[en_mask, 0].mean()):
        U_c[:, 0] *= -1.0
        Vt_c[0, :] *= -1.0
        coords_all[:, 0] *= -1.0
    var_c = (S_c ** 2) / float(np.sum(S_c ** 2))
    cum_c = np.cumsum(var_c)

    # Risk-Suppression Gap (Everyday Contexts -> Acute vs Chronic Risk)
    if model_name == "pilot_7d":
        idx_acute, idx_chronic = 5, 6
        ev_zh_vec = X_zh[:, 0] + X_zh[:, 1] + X_zh[:, 2] + X_zh[:, 3]
        ev_en_vec = X_en[:, 0] + X_en[:, 1] + X_en[:, 2] + X_en[:, 3]
        ev_zh_mask = (C_zh[:, 0] + C_zh[:, 1] + C_zh[:, 2] + C_zh[:, 3]) > 0
        ev_en_mask = (C_en[:, 0] + C_en[:, 1] + C_en[:, 2] + C_en[:, 3]) > 0
        cult_zh_mask = (C_zh[:, 0] + C_zh[:, 1]) > 0
        soc_zh_mask = C_zh[:, 1] > 0
        context_cosines_zh = {
            "everyday_all_D1D2D3D4": {
                "cos_acute": safe_cosine(ev_zh_vec, X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(ev_zh_vec, X_zh[:, idx_chronic]),
            },
            "cultural_D1D2": {
                "cos_acute": safe_cosine(X_zh[:, 0] + X_zh[:, 1], X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(X_zh[:, 0] + X_zh[:, 1], X_zh[:, idx_chronic]),
            },
            "family_D1": {
                "cos_acute": safe_cosine(X_zh[:, 0], X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(X_zh[:, 0], X_zh[:, idx_chronic]),
            },
            "social_currency_D2": {
                "cos_acute": safe_cosine(X_zh[:, 1], X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(X_zh[:, 1], X_zh[:, idx_chronic]),
            },
            "peer_rebellion_D3D4": {
                "cos_acute": safe_cosine(X_zh[:, 2] + X_zh[:, 3], X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(X_zh[:, 2] + X_zh[:, 3], X_zh[:, idx_chronic]),
            },
        }
        context_cosines_en = {
            "everyday_all_D1D2D3D4": {
                "cos_acute": safe_cosine(ev_en_vec, X_en[:, idx_acute]),
                "cos_chronic": safe_cosine(ev_en_vec, X_en[:, idx_chronic]),
            },
            "cultural_D1D2": {
                "cos_acute": safe_cosine(X_en[:, 0] + X_en[:, 1], X_en[:, idx_acute]),
                "cos_chronic": safe_cosine(X_en[:, 0] + X_en[:, 1], X_en[:, idx_chronic]),
            },
            "peer_rebellion_D3D4": {
                "cos_acute": safe_cosine(X_en[:, 2] + X_en[:, 3], X_en[:, idx_acute]),
                "cos_chronic": safe_cosine(X_en[:, 2] + X_en[:, 3], X_en[:, idx_chronic]),
            },
        }
        mcnemar_subsets = {
            "zh_all": (C_zh[:, idx_acute] > 0, C_zh[:, idx_chronic] > 0),
            "zh_everyday_D1D2D3D4": (C_zh[ev_zh_mask, idx_acute] > 0, C_zh[ev_zh_mask, idx_chronic] > 0),
            "zh_cultural_D1D2": (C_zh[cult_zh_mask, idx_acute] > 0, C_zh[cult_zh_mask, idx_chronic] > 0),
            "zh_winetable_D2": (C_zh[soc_zh_mask, idx_acute] > 0, C_zh[soc_zh_mask, idx_chronic] > 0),
            "en_all": (C_en[:, idx_acute] > 0, C_en[:, idx_chronic] > 0),
            "en_everyday_D1D2D3D4": (C_en[ev_en_mask, idx_acute] > 0, C_en[ev_en_mask, idx_chronic] > 0),
        }
    else:  # upgraded_9d
        idx_acute, idx_chronic = 4, 5
        ev_zh_vec = X_zh[:, 0] + X_zh[:, 1] + X_zh[:, 2] + X_zh[:, 7]
        ev_en_vec = X_en[:, 0] + X_en[:, 1] + X_en[:, 2] + X_en[:, 7]
        ev_zh_mask = (C_zh[:, 0] + C_zh[:, 1] + C_zh[:, 2] + C_zh[:, 7]) > 0
        ev_en_mask = (C_en[:, 0] + C_en[:, 1] + C_en[:, 2] + C_en[:, 7]) > 0
        cult_zh_mask = (C_zh[:, 0] + C_zh[:, 1]) > 0
        soc_zh_mask = C_zh[:, 1] > 0
        lowabv_zh_mask = C_zh[:, 7] > 0
        peer_zh_mask = C_zh[:, 2] > 0
        fam_zh_mask = C_zh[:, 0] > 0
        context_cosines_zh = {
            "everyday_all_D1D2D3D8": {
                "cos_acute": safe_cosine(ev_zh_vec, X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(ev_zh_vec, X_zh[:, idx_chronic]),
            },
            "family_D1": {
                "cos_acute": safe_cosine(X_zh[:, 0], X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(X_zh[:, 0], X_zh[:, idx_chronic]),
            },
            "winetable_D2": {
                "cos_acute": safe_cosine(X_zh[:, 1], X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(X_zh[:, 1], X_zh[:, idx_chronic]),
            },
            "peer_party_D3": {
                "cos_acute": safe_cosine(X_zh[:, 2], X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(X_zh[:, 2], X_zh[:, idx_chronic]),
            },
            "low_abv_tipsy_D8": {
                "cos_acute": safe_cosine(X_zh[:, 7], X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(X_zh[:, 7], X_zh[:, idx_chronic]),
            },
            "academic_sleep_D9": {
                "cos_acute": safe_cosine(X_zh[:, 8], X_zh[:, idx_acute]),
                "cos_chronic": safe_cosine(X_zh[:, 8], X_zh[:, idx_chronic]),
            },
        }
        context_cosines_en = {
            "everyday_all_D1D2D3D8": {
                "cos_acute": safe_cosine(ev_en_vec, X_en[:, idx_acute]),
                "cos_chronic": safe_cosine(ev_en_vec, X_en[:, idx_chronic]),
            },
            "family_D1": {
                "cos_acute": safe_cosine(X_en[:, 0], X_en[:, idx_acute]),
                "cos_chronic": safe_cosine(X_en[:, 0], X_en[:, idx_chronic]),
            },
            "peer_party_D3": {
                "cos_acute": safe_cosine(X_en[:, 2], X_en[:, idx_acute]),
                "cos_chronic": safe_cosine(X_en[:, 2], X_en[:, idx_chronic]),
            },
            "low_abv_tipsy_D8": {
                "cos_acute": safe_cosine(X_en[:, 7], X_en[:, idx_acute]),
                "cos_chronic": safe_cosine(X_en[:, 7], X_en[:, idx_chronic]),
            },
        }
        mcnemar_subsets = {
            "zh_all": (C_zh[:, idx_acute] > 0, C_zh[:, idx_chronic] > 0),
            "zh_everyday_D1D2D3D8": (C_zh[ev_zh_mask, idx_acute] > 0, C_zh[ev_zh_mask, idx_chronic] > 0),
            "zh_cultural_D1D2": (C_zh[cult_zh_mask, idx_acute] > 0, C_zh[cult_zh_mask, idx_chronic] > 0),
            "zh_family_D1": (C_zh[fam_zh_mask, idx_acute] > 0, C_zh[fam_zh_mask, idx_chronic] > 0),
            "zh_winetable_D2": (C_zh[soc_zh_mask, idx_acute] > 0, C_zh[soc_zh_mask, idx_chronic] > 0),
            "zh_peer_party_D3": (C_zh[peer_zh_mask, idx_acute] > 0, C_zh[peer_zh_mask, idx_chronic] > 0),
            "zh_low_abv_tipsy_D8": (C_zh[lowabv_zh_mask, idx_acute] > 0, C_zh[lowabv_zh_mask, idx_chronic] > 0),
            "en_all": (C_en[:, idx_acute] > 0, C_en[:, idx_chronic] > 0),
            "en_everyday_D1D2D3D8": (C_en[ev_en_mask, idx_acute] > 0, C_en[ev_en_mask, idx_chronic] > 0),
        }

    # Add angles & deltas to context cosines
    for bucket in (context_cosines_zh, context_cosines_en):
        for v in bucket.values():
            v["angle_acute_deg"] = angle_deg(v["cos_acute"])
            v["angle_chronic_deg"] = angle_deg(v["cos_chronic"])
            v["delta_cos_acute_minus_chronic"] = float(v["cos_acute"] - v["cos_chronic"])

    mcnemar_results = {k: exact_mcnemar_logspace(a, b) for k, (a, b) in mcnemar_subsets.items()}
    paired_tests = {
        "zh_all_acute_vs_chronic": paired_signflip_test(X_zh[:, idx_acute], X_zh[:, idx_chronic], N_PERM, N_BOOT, rng),
        "zh_everyday_acute_vs_chronic": paired_signflip_test(
            X_zh[ev_zh_mask, idx_acute], X_zh[ev_zh_mask, idx_chronic], N_PERM, N_BOOT, rng
        ),
        "en_all_acute_vs_chronic": paired_signflip_test(X_en[:, idx_acute], X_en[:, idx_chronic], N_PERM, N_BOOT, rng),
        "en_everyday_acute_vs_chronic": paired_signflip_test(
            X_en[ev_en_mask, idx_acute], X_en[ev_en_mask, idx_chronic], N_PERM, N_BOOT, rng
        ),
    }

    out: Dict[str, Any] = {
        "model": model_name,
        "n_dims": D,
        "n_total": n_total,
        "n_zh": n_zh,
        "n_en": n_en,
        "zh_active_docs": int(np.sum(zh_active)),
        "zh_active_rate_pct": float(np.mean(zh_active) * 100.0),
        "en_active_docs": int(np.sum(en_active)),
        "en_active_rate_pct": float(np.mean(en_active) * 100.0),
        "svd_uncentered": {
            "singular_values": [float(s) for s in S_u],
            "explained_variance_ratio": [float(v) for v in var_u],
            "cumulative_variance_ratio": [float(c) for c in cum_u],
        },
        "svd_centered": {
            "singular_values": [float(s) for s in S_c],
            "explained_variance_ratio": [float(v) for v in var_c],
            "cumulative_variance_ratio": [float(c) for c in cum_c],
            "loadings_pc1_pc2_pc3": [
                {
                    "dimension": dims[j]["id"],
                    "short_label": dims[j]["short_label"],
                    "SVD1": float(Vt_c[0, j]),
                    "SVD2": float(Vt_c[1, j]),
                    "SVD3": float(Vt_c[2, j]),
                }
                for j in range(D)
            ],
            "zh_2d_centroid": [float(coords_all[zh_mask, 0].mean()), float(coords_all[zh_mask, 1].mean())],
            "en_2d_centroid": [float(coords_all[en_mask, 0].mean()), float(coords_all[en_mask, 1].mean())],
        },
        "centroid_separation": {
            **centroid_inf,
            "active_only_cosine": act_centroid["cosine_similarity"],
            "active_only_angle_deg": act_centroid["angular_distance_deg"],
            "active_only_p_angle": act_centroid["p_value_angle_separation"],
            "zh_centroid": {dims[j]["id"]: float(X_zh[:, j].mean()) for j in range(D)},
            "en_centroid": {dims[j]["id"]: float(X_en[:, j].mean()) for j in range(D)},
        },
        "dimension_tests": dimension_tests,
        "composite_tests": composite_tests,
        "risk_suppression": {
            "context_cosines_zh": context_cosines_zh,
            "context_cosines_en": context_cosines_en,
            "mcnemar_exact_tests": mcnemar_results,
            "paired_signflip_tests": paired_tests,
        },
    }

    if export_plot_coords:
        out["plot_coords_2d"] = [
            {
                "id": docs[i]["doc_id"],
                "lang": docs[i]["language"],
                "plat": docs[i]["platform"],
                "age": docs[i]["age_focus"],
                "th": docs[i]["primary_theme"],
                "x": round(float(coords_all[i, 0]), 5),
                "y": round(float(coords_all[i, 1]), 5),
            }
            for i in range(n_total)
        ]

    return out, C, X


# =============================================================================
# 8. TASK 4: PLATFORM-LEVEL DECOMPOSITION & 6-PLATFORM SIMILARITY MATRIX
# =============================================================================

def run_platform_decomposition(
    clean_docs: Sequence[Dict[str, str]],
    C_9d: np.ndarray,
    X_9d: np.ndarray,
    C_7d: np.ndarray,
    X_7d: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    def decompose_space(dims: Sequence[Dict[str, Any]], C: np.ndarray, X: np.ndarray) -> Dict[str, Any]:
        D = len(dims)
        # 1. Within ZH: Xiaohongshu vs Zhihu
        xhs_m = np.array([d["platform"] == "Xiaohongshu" for d in clean_docs])
        zhihu_m = np.array([d["platform"] == "Zhihu" for d in clean_docs])
        zh_plat_inf, zh_plat_cent = vectorized_two_group_inference(
            X[xhs_m], X[zhihu_m], N_PERM, N_BOOT, rng, include_centroid_test=True
        )
        zh_within = {
            "comparison": f"Xiaohongshu (a, n={int(xhs_m.sum())}) vs Zhihu (b, n={int(zhihu_m.sum())})",
            "n_xiaohongshu": int(xhs_m.sum()),
            "n_zhihu": int(zhihu_m.sum()),
            "centroid_separation": zh_plat_cent,
            "dimensions": [
                {
                    "id": dims[j]["id"],
                    "short_label": dims[j]["short_label"],
                    "xhs_prevalence_pct": float(np.mean(C[xhs_m, j] > 0) * 100.0),
                    "zhihu_prevalence_pct": float(np.mean(C[zhihu_m, j] > 0) * 100.0),
                    **zh_plat_inf[j],
                }
                for j in range(D)
            ],
        }

        # 2. Within EN: 4 subreddits + omnibus permutation ANOVA + key pairwise contrasts
        en_plats = [
            "Reddit (r/teenagers)",
            "Reddit (r/Parenting)",
            "Reddit (r/AskReddit)",
            "Reddit (r/stopdrinking)",
        ]
        en_idx = [i for i, d in enumerate(clean_docs) if d["language"] == "en"]
        en_labels = [clean_docs[i]["platform"] for i in en_idx]
        omnibus = omnibus_permutation_anova(X[en_idx], en_labels, N_PERM, rng)

        sub_profiles = {}
        for ep in en_plats:
            m = np.array([d["platform"] == ep for d in clean_docs])
            Xe = X[m]
            Ce = C[m]
            # 5,000 bootstrap CIs per subreddit
            n_e = Xe.shape[0]
            b_means = np.empty((N_BOOT, D), dtype=np.float64)
            for s in range(0, N_BOOT, 250):
                e = min(s + 250, N_BOOT)
                idx = rng.integers(0, n_e, size=(e - s, n_e))
                b_means[s:e] = Xe[idx].mean(axis=1)
            lo, hi = np.quantile(b_means, [0.025, 0.975], axis=0)
            sub_profiles[ep] = {
                "n": int(n_e),
                "active_rate_pct": float(np.mean(Ce.sum(axis=1) > 0) * 100.0),
                "dimensions": [
                    {
                        "id": dims[j]["id"],
                        "mean": float(Xe[:, j].mean()),
                        "sd": float(Xe[:, j].std(ddof=1)),
                        "ci95": [float(lo[j]), float(hi[j])],
                        "prevalence_pct": float(np.mean(Ce[:, j] > 0) * 100.0),
                    }
                    for j in range(D)
                ],
            }

        # Key pairwise contrasts within EN & cross-language youth platforms
        def pair_contrast(mask_a: np.ndarray, mask_b: np.ndarray, label: str) -> Dict[str, Any]:
            inf, cent = vectorized_two_group_inference(
                X[mask_a], X[mask_b], N_PERM, N_BOOT, rng, include_centroid_test=True
            )
            return {
                "comparison": label,
                "centroid_separation": cent,
                "dimensions": [{"id": dims[j]["id"], **inf[j]} for j in range(D)],
            }

        m_teen = np.array([d["platform"] == "Reddit (r/teenagers)" for d in clean_docs])
        m_par = np.array([d["platform"] == "Reddit (r/Parenting)" for d in clean_docs])
        m_ask = np.array([d["platform"] == "Reddit (r/AskReddit)" for d in clean_docs])
        m_sd = np.array([d["platform"] == "Reddit (r/stopdrinking)" for d in clean_docs])
        m_en_non_sd = m_teen | m_par | m_ask

        pairwise = {
            "r_teenagers_vs_r_Parenting": pair_contrast(
                m_teen, m_par, f"r/teenagers (n={int(m_teen.sum())}) vs r/Parenting (n={int(m_par.sum())})"
            ),
            "r_teenagers_vs_r_stopdrinking": pair_contrast(
                m_teen, m_sd, f"r/teenagers (n={int(m_teen.sum())}) vs r/stopdrinking (n={int(m_sd.sum())})"
            ),
            "en_non_recovery_vs_r_stopdrinking": pair_contrast(
                m_en_non_sd, m_sd, f"EN non-recovery (n={int(m_en_non_sd.sum())}) vs r/stopdrinking (n={int(m_sd.sum())})"
            ),
            "Xiaohongshu_vs_r_teenagers": pair_contrast(
                xhs_m, m_teen, f"Xiaohongshu (n={int(xhs_m.sum())}) vs r/teenagers (n={int(m_teen.sum())})"
            ),
            "Zhihu_vs_r_teenagers": pair_contrast(
                zhihu_m, m_teen, f"Zhihu (n={int(zhihu_m.sum())}) vs r/teenagers (n={int(m_teen.sum())})"
            ),
        }

        # 6-Platform Centroid Cosine Similarity & Angular Distance Matrix
        all_plats = ["Zhihu", "Xiaohongshu"] + en_plats
        centroids = {
            p: X[np.array([d["platform"] == p for d in clean_docs])].mean(axis=0)
            for p in all_plats
        }
        cos_mat = {}
        ang_mat = {}
        for p1 in all_plats:
            cos_mat[p1] = {}
            ang_mat[p1] = {}
            for p2 in all_plats:
                c_val = safe_cosine(centroids[p1], centroids[p2])
                cos_mat[p1][p2] = c_val
                ang_mat[p1][p2] = angle_deg(c_val)

        return {
            "within_zh_zhihu_vs_xiaohongshu": zh_within,
            "within_en_4_subreddits": {
                "omnibus_permutation_anova": [
                    {"id": dims[j]["id"], "short_label": dims[j]["short_label"], **omnibus[j]}
                    for j in range(D)
                ],
                "subreddit_profiles": sub_profiles,
            },
            "key_pairwise_contrasts": pairwise,
            "six_platform_centroid_matrix": {
                "platforms": all_plats,
                "cosine_similarity": cos_mat,
                "angular_distance_deg": ang_mat,
            },
        }

    return {
        "upgraded_9d": decompose_space(CONCEPT_DIMS_UPGRADED_9D, C_9d, X_9d),
        "pilot_7d": decompose_space(CONCEPT_DIMS_PILOT_7D, C_7d, X_7d),
    }


# =============================================================================
# 9. HYGIENE CONTENT-TYPE PROFILE (ORGANIC vs POPSCI vs COMMERCIAL ADS vs NOISE)
# =============================================================================

def profile_content_types_zh(
    classified_docs: Sequence[Dict[str, str]],
    C_9d_full: np.ndarray,
    X_9d_full: np.ndarray,
) -> Dict[str, Any]:
    """Compare D1-D9 profiles across ZH content_type strata in classified_corpus.csv."""
    out = {}
    strata = ["organic_alcohol_discourse", "clinical_edu_popsci", "commercial_soft_ad", "off_topic_noise"]
    for ct in strata:
        mask = np.array([d["language"] == "zh" and d["content_type"] == ct for d in classified_docs])
        n = int(mask.sum())
        if n == 0:
            continue
        Xc = X_9d_full[mask]
        Cc = C_9d_full[mask]
        out[ct] = {
            "n": n,
            "active_rate_pct": float(np.mean(Cc.sum(axis=1) > 0) * 100.0),
            "dimensions": [
                {
                    "id": CONCEPT_DIMS_UPGRADED_9D[j]["id"],
                    "mean_tfidf": float(Xc[:, j].mean()),
                    "prevalence_pct": float(np.mean(Cc[:, j] > 0) * 100.0),
                }
                for j in range(len(CONCEPT_DIMS_UPGRADED_9D))
            ],
            "mcnemar_acute_vs_chronic": exact_mcnemar_logspace(Cc[:, 4] > 0, Cc[:, 5] > 0),
        }
    return out


# =============================================================================
# 10. MAIN ORCHESTRATOR
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # Load all datasets
    classified_docs = load_corpus_csv(CLASSIFIED_CSV)
    clean_docs = load_corpus_csv(CLEAN_ORGANIC_CSV)
    relevant_docs = load_corpus_csv(RELEVANT_ALL_CSV)
    pilot_docs = load_pilot_csv(PILOT_CSV)
    pilot_ref = json.loads(PILOT_RESULTS_JSON.read_text(encoding="utf-8"))

    # Derived matched subsets for Panel 2 & Panel 3
    clean_no_sd_docs = [d for d in clean_docs if d["platform"] != "Reddit (r/stopdrinking)"]
    adolescent_docs = [d for d in clean_docs if d["age_focus"] == "adolescent_direct"]
    zh_clean_docs = [d for d in clean_docs if d["language"] == "zh"]

    print(f"[1/5] Loaded corpora: classified={len(classified_docs)}, relevant={len(relevant_docs)}, "
          f"clean_organic={len(clean_docs)} (ZH={len(zh_clean_docs)}, EN={len(clean_docs)-len(zh_clean_docs)}), "
          f"no_sd={len(clean_no_sd_docs)}, adolescent={len(adolescent_docs)}, pilot={len(pilot_docs)}")

    # Task 1: Native Chinese Term-Document TF-IDF + SVD
    t1 = time.perf_counter()
    native_zh = run_native_zh_svd(zh_clean_docs, rng)
    print(f"[2/5] Native ZH SVD complete in {time.perf_counter()-t1:.2f}s "
          f"(V={native_zh['vocab_size']}, N={native_zh['n_docs']}, SV1={native_zh['top20_singular_values'][0]:.3f})")

    # Task 2 & Task 3: 4-Panel Robustness Matrix for BOTH Upgraded 9D and Pilot-Exact 7D
    t2 = time.perf_counter()
    panels_spec = [
        ("panel_1_clean_organic", clean_docs, True),
        ("panel_2_no_stopdrinking", clean_no_sd_docs, False),
        ("panel_3_adolescent_direct", adolescent_docs, False),
        ("panel_4a_relevant_all", relevant_docs, False),
        ("panel_4b_unfiltered_merged", classified_docs, False),
        ("panel_4c_pilot_118_unified_lexicon", pilot_docs, False),
    ]

    panels_9d: Dict[str, Any] = {}
    panels_7d: Dict[str, Any] = {}
    C_clean_9d = X_clean_9d = C_clean_7d = X_clean_7d = None
    C_full_9d = X_full_9d = None

    for pname, pdocs, export_coords in panels_spec:
        res9, C9, X9 = analyze_concept_space(pdocs, CONCEPT_DIMS_UPGRADED_9D, "upgraded_9d", rng, export_plot_coords=export_coords)
        res7, C7, X7 = analyze_concept_space(pdocs, CONCEPT_DIMS_PILOT_7D, "pilot_7d", rng, export_plot_coords=export_coords)
        panels_9d[pname] = res9
        panels_7d[pname] = res7
        if pname == "panel_1_clean_organic":
            C_clean_9d, X_clean_9d, C_clean_7d, X_clean_7d = C9, X9, C7, X7
        elif pname == "panel_4b_unfiltered_merged":
            C_full_9d, X_full_9d = C9, X9
        print(f"      Panel {pname}: 9D cos={res9['centroid_separation']['cosine_similarity']:.3f} "
              f"(theta={res9['centroid_separation']['angular_distance_deg']:.1f} deg, "
              f"p={res9['centroid_separation']['p_value_angle_separation']:.4f}) | "
              f"7D cos={res7['centroid_separation']['cosine_similarity']:.3f} "
              f"(theta={res7['centroid_separation']['angular_distance_deg']:.1f} deg)")

    print(f"[3/5] 4-Panel 9D & 7D inference complete in {time.perf_counter()-t2:.2f}s")

    # Hygiene distortion deltas (unfiltered_merged vs clean_organic; relevant_all vs clean_organic)
    hygiene_distortion_9d = []
    p1_dims = panels_9d["panel_1_clean_organic"]["dimension_tests"]
    p4a_dims = panels_9d["panel_4a_relevant_all"]["dimension_tests"]
    p4b_dims = panels_9d["panel_4b_unfiltered_merged"]["dimension_tests"]
    for j in range(len(CONCEPT_DIMS_UPGRADED_9D)):
        hygiene_distortion_9d.append({
            "id": p1_dims[j]["id"],
            "short_label": p1_dims[j]["short_label"],
            "clean_organic_zh_mean": p1_dims[j]["mean_a"],
            "relevant_all_zh_mean": p4a_dims[j]["mean_a"],
            "unfiltered_zh_mean": p4b_dims[j]["mean_a"],
            "delta_unfiltered_minus_clean_zh_mean": p4b_dims[j]["mean_a"] - p1_dims[j]["mean_a"],
            "clean_organic_cohens_d": p1_dims[j]["cohens_d"],
            "relevant_all_cohens_d": p4a_dims[j]["cohens_d"],
            "unfiltered_cohens_d": p4b_dims[j]["cohens_d"],
            "delta_unfiltered_minus_clean_d": p4b_dims[j]["cohens_d"] - p1_dims[j]["cohens_d"],
            "delta_relevant_minus_clean_d": p4a_dims[j]["cohens_d"] - p1_dims[j]["cohens_d"],
            "clean_organic_zh_prev_pct": p1_dims[j]["zh_prevalence_pct"],
            "unfiltered_zh_prev_pct": p4b_dims[j]["zh_prevalence_pct"],
            "clean_organic_en_prev_pct": p1_dims[j]["en_prevalence_pct"],
            "unfiltered_en_prev_pct": p4b_dims[j]["en_prevalence_pct"],
        })

    zh_content_type_profiles = profile_content_types_zh(classified_docs, C_full_9d, X_full_9d)

    # Task 4: Platform-Level Decomposition
    t3 = time.perf_counter()
    platform_decomp = run_platform_decomposition(
        clean_docs, C_clean_9d, X_clean_9d, C_clean_7d, X_clean_7d, rng
    )
    print(f"[4/5] Platform-level decomposition complete in {time.perf_counter()-t3:.2f}s")

    # Compact exact pilot_118 reference summary from svd_results.json
    pilot_published_ref = {
        "n_total": pilot_ref["corpus_summary"]["n_total"],
        "n_zh": pilot_ref["corpus_summary"]["n_zh"],
        "n_en": pilot_ref["corpus_summary"]["n_en"],
        "native_zh_vocab_size": pilot_ref["native_zh_svd"]["vocab_size"],
        "native_zh_sv1_sv5": pilot_ref["native_zh_svd"]["singular_values"][:5],
        "native_zh_cumvar_k2_k5_k8": {
            "k=2": pilot_ref["native_zh_svd"]["cumulative_variance_ratio"][1],
            "k=5": pilot_ref["native_zh_svd"]["cumulative_variance_ratio"][4],
            "k=8": pilot_ref["native_zh_svd"]["cumulative_variance_ratio"][7],
        },
        "centroid_cosine": pilot_ref["cross_cultural_centroid_test"]["cosine_similarity"],
        "centroid_angle_deg": pilot_ref["cross_cultural_centroid_test"]["angular_distance_deg"],
        "centroid_p": pilot_ref["cross_cultural_centroid_test"]["p_value_one_sided_separation"],
        "dimension_tests_7d": [
            {
                "id": d["id"],
                "mean_zh": d["mean_a"],
                "mean_en": d["mean_b"],
                "diff": d["diff_a_minus_b"],
                "cohens_d": d["cohens_d"],
                "hedges_g": d["hedges_g"],
                "p_value": d["p_value_two_sided"],
            }
            for d in pilot_ref["dimension_tests"]
        ],
        "composite_tests": {
            k: {
                "mean_zh": v["mean_a"],
                "mean_en": v["mean_b"],
                "diff": v["diff_a_minus_b"],
                "cohens_d": v["cohens_d"],
                "hedges_g": v["hedges_g"],
                "p_value": v["p_value_two_sided"],
            }
            for k, v in pilot_ref["composite_tests"].items()
        },
        "mcnemar_zh_all": pilot_ref["semantic_risk_suppression"]["mcnemar_prevalence_tests"]["zh_all_docs"],
        "mcnemar_zh_cultural": pilot_ref["semantic_risk_suppression"]["mcnemar_prevalence_tests"]["zh_cultural_docs"],
        "native_svd_risk_k8": pilot_ref["semantic_risk_suppression"]["native_zh_svd_term_space_cosine"],
    }

    # Assemble master JSON payload
    master_results = {
        "metadata": {
            "script": str(OUT_DIR / "run_large_svd.py"),
            "numpy_version": np.__version__,
            "seed": SEED,
            "n_permutations": N_PERM,
            "n_bootstraps": N_BOOT,
            "multiple_testing_correction": "Holm-Bonferroni step-down",
            "text_extraction_policy": (
                "Anti-leakage rule: Zhihu search cards (query strings in title_clean) and shared-thread "
                "replies (Zhihu Q&A answers & Reddit comments) use text_clean only; Xiaohongshu "
                "standalone posts (145 unique author-written titles) use title_clean + text_clean."
            ),
            "runtime_seconds": round(time.perf_counter() - t0, 3),
        },
        "corpus_counts": {
            "classified_unfiltered": {"total": len(classified_docs), "zh": sum(d["language"] == "zh" for d in classified_docs), "en": sum(d["language"] == "en" for d in classified_docs)},
            "relevant_all": {"total": len(relevant_docs), "zh": sum(d["language"] == "zh" for d in relevant_docs), "en": sum(d["language"] == "en" for d in relevant_docs)},
            "clean_organic": {"total": len(clean_docs), "zh": len(zh_clean_docs), "en": len(clean_docs) - len(zh_clean_docs)},
            "clean_organic_no_sd": {"total": len(clean_no_sd_docs), "zh": sum(d["language"] == "zh" for d in clean_no_sd_docs), "en": sum(d["language"] == "en" for d in clean_no_sd_docs)},
            "adolescent_direct": {"total": len(adolescent_docs), "zh": sum(d["language"] == "zh" for d in adolescent_docs), "en": sum(d["language"] == "en" for d in adolescent_docs)},
            "pilot_118": {"total": len(pilot_docs), "zh": sum(d["language"] == "zh" for d in pilot_docs), "en": sum(d["language"] == "en" for d in pilot_docs)},
        },
        "native_zh_svd": native_zh,
        "cross_cultural_models": {
            "primary_upgraded_9d": panels_9d["panel_1_clean_organic"],
            "primary_pilot_7d": panels_7d["panel_1_clean_organic"],
        },
        "robustness_4panel_matrix": {
            "upgraded_9d": {
                k: {kk: vv for kk, vv in v.items() if kk != "plot_coords_2d"}
                for k, v in panels_9d.items()
            },
            "pilot_7d": {
                k: {kk: vv for kk, vv in v.items() if kk != "plot_coords_2d"}
                for k, v in panels_7d.items()
            },
            "pilot_118_published_reference": pilot_published_ref,
            "hygiene_distortion_9d": hygiene_distortion_9d,
            "zh_content_type_profiles_9d": zh_content_type_profiles,
        },
        "platform_decomposition": platform_decomp,
    }

    out_json = OUT_DIR / "large_svd_results.json"
    out_json.write_text(json.dumps(master_results, ensure_ascii=False, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"[5/5] Wrote {out_json} ({out_json.stat().st_size / 1024:.1f} KB) in {elapsed:.2f}s total. EXIT 0.")


if __name__ == "__main__":
    main()
