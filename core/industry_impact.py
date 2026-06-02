"""行业影响评估模块。

按行业定位评估事件对产能的影响，并给出影响力评级（S/A/B/C级）。
"""

from typing import Any

from utils.logger import get_logger

logger = get_logger()


class IndustryImpactAssessor:
    """行业影响评估器。"""

    # 主要行业分类及关键产能指标
    INDUSTRY_CAPACITY_INDICATORS = {
        "半导体": ["晶圆产能", "先进制程占比", "设备国产化率"],
        "新能源": ["电池产能", "装机量", "组件出货量"],
        "汽车": ["整车产能利用率", "新能源车渗透率", "零部件自给率"],
        "化工": ["产能利用率", "库存周转", "原材料成本占比"],
        "钢铁": ["粗钢产能", "产能利用率", "库存水平"],
        "煤炭": ["原煤产量", "产能利用率", "库存天数"],
        "电力": ["发电装机量", "利用小时数", "清洁能源占比"],
        "医药": ["原料药产能", "制剂产能", "研发投入占比"],
        "食品饮料": ["产能利用率", "渠道库存", "新品占比"],
        "房地产": ["新开工面积", "竣工面积", "库存去化周期"],
        "银行": ["信贷投放", "不良率", "净息差"],
        "券商": ["经纪业务", "资管规模", "投行收入"],
        "保险": ["保费收入", "赔付率", "投资收益率"],
        "通信": ["5G基站数", "用户ARPU", "流量增速"],
        "计算机": ["云服务收入", "软件收入", "订单增速"],
        "传媒": ["广告收入", "用户时长", "付费率"],
        "有色金属": ["冶炼产能", "库存水平", "加工费"],
        "建筑材料": ["水泥产能", "玻璃产能", "产能利用率"],
        "机械设备": ["订单增速", "产能利用率", "出口占比"],
        "电子": ["PCB产能", "面板产能", "产能利用率"],
    }

    # 事件类型对产能的影响方向映射
    EVENT_IMPACT_DIRECTION = {
        "政策利好": "positive",
        "政策支持": "positive",
        "补贴": "positive",
        "减税": "positive",
        "产能扩张": "positive",
        "订单增长": "positive",
        "技术突破": "positive",
        "产品涨价": "positive",
        "政策收紧": "negative",
        "限产": "negative",
        "环保督查": "negative",
        "原材料涨价": "negative",
        "关税": "negative",
        "贸易摩擦": "negative",
        "产能过剩": "negative",
        "需求下滑": "negative",
        "安全事故": "negative",
        "召回": "negative",
        "监管调查": "negative",
        "停产": "negative",
    }

    def assess(
        self,
        event_text: str,
        stock_code: str | None = None,
        stock_name: str = "",
        industry: str = "",
        technical_score: float = 0.0,
    ) -> dict[str, Any]:
        """评估事件对行业的产能影响。

        Args:
            event_text: 事件文本
            stock_code: 股票代码
            stock_name: 股票名称
            industry: 所属行业（如已知）
            technical_score: 技术面评分（-100到+100）

        Returns:
            {
                "industry": str,              # 所属行业
                "capacity_indicators": list,  # 相关产能指标
                "impact_direction": str,      # 影响方向
                "impact_magnitude": str,      # 影响程度描述
                "impact_score": float,        # 影响分数 0-100
                "influence_level": str,       # S/A/B/C级
                "affected_segments": list,    # 受影响细分环节
                "chain_reaction": str,        # 产业链传导分析
                "time_horizon": str,          # 影响时间维度
                "confidence": float,          # 评估置信度
            }
        """
        # 1. 识别行业
        detected_industry = industry or self._detect_industry(
            event_text, stock_code, stock_name
        )

        # 2. 判断影响方向
        direction, direction_score = self._detect_impact_direction(event_text)

        # 3. 判断影响程度
        magnitude, magnitude_score = self._assess_magnitude(
            event_text, detected_industry
        )

        # 4. 计算综合影响分数
        impact_score = self._calculate_impact_score(
            direction_score, magnitude_score, technical_score
        )

        # 5. 影响力评级
        influence_level = self._score_to_level(impact_score)

        # 6. 受影响细分环节
        segments = self._identify_affected_segments(event_text, detected_industry)

        # 7. 产业链传导
        chain = self._analyze_chain_reaction(event_text, detected_industry, direction)

        # 8. 时间维度
        time_horizon = self._estimate_time_horizon(event_text)

        # 9. 置信度
        confidence = self._calculate_confidence(detected_industry, stock_code)

        return {
            "industry": detected_industry,
            "capacity_indicators": self.INDUSTRY_CAPACITY_INDICATORS.get(
                detected_industry, ["产能利用率", "订单增速", "库存水平"]
            ),
            "impact_direction": direction,
            "impact_magnitude": magnitude,
            "impact_score": round(impact_score, 1),
            "influence_level": influence_level,
            "affected_segments": segments,
            "chain_reaction": chain,
            "time_horizon": time_horizon,
            "confidence": round(confidence, 2),
        }

    def _detect_industry(
        self, event_text: str, stock_code: str | None, stock_name: str
    ) -> str:
        """从事件文本和股票信息中识别行业。"""
        text = f"{event_text} {stock_name}"

        # 按关键词匹配行业
        industry_keywords = {
            "半导体": ["半导体", "芯片", "晶圆", "光刻", "IC", "集成电路"],
            "新能源": ["新能源", "光伏", "风电", "储能", "锂电池", "氢能"],
            "汽车": ["汽车", "整车", "电动车", "新能源车", "自动驾驶"],
            "化工": ["化工", "化学", "化肥", "农药", "新材料"],
            "钢铁": ["钢铁", "钢材", "铁矿石", "螺纹钢"],
            "煤炭": ["煤炭", "煤矿", "焦煤", "动力煤"],
            "电力": ["电力", "发电", "电网", "核电", "水电"],
            "医药": ["医药", "药品", "疫苗", "生物", "医疗器械"],
            "食品饮料": ["食品", "饮料", "白酒", "啤酒", "乳制品"],
            "房地产": ["房地产", "地产", "楼盘", "土地", "物业"],
            "银行": ["银行", "信贷", "存款", "贷款", "LPR"],
            "券商": ["券商", "证券", "投行", "经纪"],
            "保险": ["保险", "保费", "寿险", "财险"],
            "通信": ["通信", "5G", "电信", "移动", "联通"],
            "计算机": ["软件", "云计算", "AI", "人工智能", "大数据"],
            "传媒": ["传媒", "广告", "影视", "游戏", "直播"],
            "有色金属": ["有色", "铜", "铝", "锌", "镍", "稀土"],
            "建筑材料": ["水泥", "玻璃", "建材", "陶瓷"],
            "机械设备": ["机械", "设备", "机床", "机器人"],
            "电子": ["电子", "PCB", "面板", "LED", "消费电子"],
        }

        for industry, keywords in industry_keywords.items():
            for kw in keywords:
                if kw in text:
                    return industry

        # 尝试从股票代码推断（简化）
        if stock_code:
            # 这里可以接入行业数据库查询
            pass

        return "其他"

    def _detect_impact_direction(self, event_text: str) -> tuple[str, float]:
        """判断事件对产能的影响方向。"""
        text = event_text.lower()

        positive_score = 0
        negative_score = 0

        for keyword, direction in self.EVENT_IMPACT_DIRECTION.items():
            if keyword in text:
                if direction == "positive":
                    positive_score += 1
                else:
                    negative_score += 1

        # 额外语义判断
        positive_words = ["增长", "提升", "扩大", "增加", "利好", "突破", "创新", "升级"]
        negative_words = ["下降", "下滑", "减少", "亏损", "停产", "裁员", "衰退", "危机"]

        for w in positive_words:
            if w in text:
                positive_score += 0.5
        for w in negative_words:
            if w in text:
                negative_score += 0.5

        if positive_score > negative_score:
            return "正向", min(positive_score * 20, 50)
        elif negative_score > positive_score:
            return "负向", -min(negative_score * 20, 50)
        else:
            return "中性", 0

    def _assess_magnitude(self, event_text: str, industry: str) -> tuple[str, float]:
        """评估影响程度。"""
        text = event_text

        # 国家级/行业级/企业级判断
        if any(w in text for w in ["国务院", "工信部", "发改委", "央行", "证监会", "国家"]):
            level = "国家级"
            base_score = 40
        elif any(w in text for w in ["行业", "协会", "产业", "板块"]):
            level = "行业级"
            base_score = 25
        elif any(w in text for w in ["龙头", "头部", "第一", "最大"]):
            level = "龙头企业级"
            base_score = 20
        else:
            level = "企业级"
            base_score = 10

        # 关键词加权
        if any(w in text for w in ["重大", "重磅", "突发", "紧急"]):
            base_score += 10
        if any(w in text for w in ["全面", "整体", "所有"]):
            base_score += 5

        # 行业特异性
        if industry in ["半导体", "新能源", "汽车"] and level == "国家级":
            base_score += 10

        magnitude_desc = f"{level}影响"
        if base_score >= 40:
            magnitude_desc += "（重大）"
        elif base_score >= 25:
            magnitude_desc += "（较大）"
        elif base_score >= 15:
            magnitude_desc += "（中等）"
        else:
            magnitude_desc += "（有限）"

        return magnitude_desc, min(base_score, 50)

    def _calculate_impact_score(
        self, direction_score: float, magnitude_score: float, technical_score: float
    ) -> float:
        """计算综合影响分数（0-100）。"""
        # 方向分数: -50 到 +50
        # 程度分数: 0 到 50
        # 技术面: -100 到 +100，归一化到 -20 到 +20

        tech_normalized = technical_score / 100 * 20

        # 综合分数（绝对值越大影响越大）
        raw_score = abs(direction_score) + magnitude_score + abs(tech_normalized) * 0.5

        # 如果方向和技术面一致，加分
        if direction_score * technical_score > 0:
            raw_score += 10

        return min(raw_score, 100)

    def _score_to_level(self, score: float) -> str:
        """将分数转换为影响力等级。"""
        if score >= 80:
            return "S级（重大）"
        elif score >= 60:
            return "A级（显著）"
        elif score >= 40:
            return "B级（中等）"
        elif score >= 20:
            return "C级（轻微）"
        else:
            return "D级（可忽略）"

    def _identify_affected_segments(self, event_text: str, industry: str) -> list[str]:
        """识别受影响的产业链环节。"""
        text = event_text
        segments = []

        # 上游
        upstream_keywords = ["原材料", "上游", "矿产", "资源", "设备", "零部件"]
        if any(kw in text for kw in upstream_keywords):
            segments.append("上游（原材料/设备）")

        # 中游
        midstream_keywords = ["制造", "生产", "加工", "中游", "组装"]
        if any(kw in text for kw in midstream_keywords):
            segments.append("中游（制造/加工）")

        # 下游
        downstream_keywords = ["销售", "终端", "下游", "消费", "应用", "渠道"]
        if any(kw in text for kw in downstream_keywords):
            segments.append("下游（销售/应用）")

        if not segments:
            segments.append("全产业链")

        return segments

    def _analyze_chain_reaction(
        self, event_text: str, industry: str, direction: str
    ) -> str:
        """分析产业链传导效应。"""
        if direction == "正向":
            if industry in ["半导体", "电子"]:
                return "技术突破→设备需求↑→材料需求↑→下游应用扩张"
            elif industry in ["新能源"]:
                return "政策利好→装机量↑→电池/组件需求↑→上游材料涨价"
            elif industry in ["汽车"]:
                return "销量增长→零部件需求↑→钢材/橡胶需求↑→物流受益"
            else:
                return "需求增长→产能扩张→上游受益→就业增加"
        elif direction == "负向":
            if industry in ["房地产"]:
                return "销售下滑→新开工↓→建材需求↓→钢铁/水泥承压"
            elif industry in ["钢铁", "煤炭"]:
                return "限产政策→供给收缩→价格上涨→下游成本压力"
            else:
                return "需求萎缩→库存积压→降价促销→利润下滑"
        else:
            return "影响方向尚不明确，需持续观察"

    def _estimate_time_horizon(self, event_text: str) -> str:
        """估计影响时间维度。"""
        text = event_text

        if any(w in text for w in ["长期", "战略", "规划", "五年", "十年"]):
            return "长期（1年以上）"
        elif any(w in text for w in ["季度", "中期", "半年", "年度"]):
            return "中期（1-12个月）"
        elif any(w in text for w in ["短期", "日内", "即时", "突发"]):
            return "短期（1个月内）"
        else:
            return "短期至中期（1周-6个月）"

    def _calculate_confidence(
        self, industry: str, stock_code: str | None
    ) -> float:
        """计算评估置信度。"""
        confidence = 0.5

        if industry != "其他":
            confidence += 0.2
        if stock_code:
            confidence += 0.2
        if industry in self.INDUSTRY_CAPACITY_INDICATORS:
            confidence += 0.1

        return min(confidence, 1.0)
