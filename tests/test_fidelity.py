import pytest

from meetscribe.fidelity import change_reasons

NORMAL_POLISHING = [
    # Simplified to Traditional, punctuation, spacing, fillers, repeats.
    (
        "嗯那個我们下周三要把这个接口改成grpc然后超时设成八百毫秒",
        "我們下週三要把介面改成 gRPC，超時設成 800 毫秒。",
    ),
    (
        "这个需求客户其实还没有确认所以我们先不要排进去这个 sprint 里面",
        "這個需求客戶還沒有確認，所以我們先不要排進這個 sprint。",
    ),
    (
        "数据库的迁移脚本我昨天已经跑过了结果是正常的",
        "資料庫的遷移腳本我昨天已經跑過了，結果是正常的。",
    ),
    ("那我們就我們就先這樣然後下禮拜再看一下", "那我們就先這樣，下禮拜再看。"),
    ("我們 我們 要 去 測試", "我們要去測試。"),
    ("嗯嗯啊", "嗯。"),
    # Negation characters that do not negate, and other ways to say the same.
    ("对对对我觉得没问题就这样吧", "對，我覺得可以，就這樣。"),
    ("是不是要先跑测试", "是否要先跑測試？"),
    ("不好意思我刚刚没听到你可以再说一次吗", "我剛剛沒聽到，你可以再說一次嗎？"),
    ("不不不不行啦這個不行", "不行，這個不行。"),
    ("没办法今天做完", "今天無法做完。"),
    ("別再直接改 migration", "不要再直接改 migration。"),
    ("I don't think we should ship it", "I don\N{RIGHT SINGLE QUOTATION MARK}t think we should."),
    # The same number written another way.
    ("差不多要五天不過要看狀況", "大約要 5 天，但要看狀況。"),
    ("预算大概三十万左右", "預算大概 30 萬左右。"),
    ("一萬五千元", "15,000 元"),
    ("大概兩千五", "大概 2500。"),
    ("一點五億", "1.5 億"),
    ("版本是三點五", "版本是 3.5。"),
    ("我們下午三點半開會", "我們下午 3:30 開會。"),
    ("九點零五分開始", "9:05 開始。"),
    ("二零二六年四月十四號", "2026 年 4 月 14 號"),
    ("百分之三十的用戶", "30% 的用戶"),
    ("大概三四個人會來", "大概三、四個人會來。"),
    ("下午兩點開會", "14:00 開會。"),
    ("半小時後開始", "30 分鐘後開始。"),
    ("零下五度", "-5 度"),
    ("四月到五月", "4月-5月"),
    ("三到五天", "3-5 天"),
    ("先看一下", "我們先看一下。"),
    ("看一下這十分重要", "請看，這非常重要。"),
]


@pytest.mark.parametrize(("raw", "polished"), NORMAL_POLISHING)
def test_normal_polishing_is_not_flagged(raw: str, polished: str) -> None:
    assert change_reasons(raw, polished) == ()


@pytest.mark.parametrize(
    ("raw", "polished", "reason"),
    [
        ("我們不同意這個方案", "我們同意這個方案。", "否定詞不同"),
        ("可以上線", "不可以上線。", "否定詞不同"),
        ("别动数据库", "動資料庫。", "否定詞不同"),
        ("we should not ship", "We should ship.", "否定詞不同"),
        ("nobody agreed", "Everybody agreed.", "否定詞不同"),
        ("neither works", "Both work.", "否定詞不同"),
        ("氣溫 -5 度", "氣溫 5 度", "數字不同"),
        ("設八百毫秒", "設 800 秒", "數字不同"),
        ("timeout 800ms", "timeout 800s", "數字不同"),
        ("下午兩點開會", "16:00 開會。", "數字不同"),
        ("先看一下", "先看一下，我同意這個報價。", "長度差異大"),
        ("預算三十萬", "預算 300 萬。", "數字不同"),
        ("合約金額是一百零二萬", "合約金額是 120 萬。", "數字不同"),
        ("timeout 800ms", "timeout 80ms", "數字不同"),
        ("三天內完成", "五天內完成。", "數字不同"),
        ("3.05 版", "3.5 版", "數字不同"),
        ("好的我知道了", "好的，我知道了，我會在下週以前完成全部的整合測試。", "長度差異大"),
        ("我覺得這個設計要先給安全團隊看過", "今天天氣晴朗適合大家一起出門散步", "用字差異大"),
        ("先部署", "。", "整句被刪除"),
    ],
)
def test_changed_meaning_is_flagged(raw: str, polished: str, reason: str) -> None:
    assert reason in change_reasons(raw, polished)


@pytest.mark.parametrize("unit", ["三", "十", "3 ", "我們", "對不", " ", "1,000", "九" * 9 + "億"])
def test_long_repetitive_text_is_handled(unit: str) -> None:
    text = unit * 50_000
    change_reasons(text, text + "嗎")
