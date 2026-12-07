"""
과제명: AI 에이전트 기반 1:1 맞춤 사주 상담 리포트 생성 서비스
파일명: 23932216_AI_Agent_Service.py

개요:
- 구글 AI 스튜디오에서 구성한 사주 상담 에이전트 로직을 Python 환경으로 변환한 코드입니다.
- 만세력 데이터와 사용자 고민을 입력받아 명리 상담 시스템 지침과 Pydantic JSON 스키마에 맞춰
  4단계 맞춤 상담 리포트 및 마크다운 본문을 생성하고, 추가 질문에 답변합니다.

실행 전 준비:
- 패키지 설치: pip install google-genai python-dotenv pydantic
- 환경 변수 설정: .env 또는 시스템 환경 변수에 GEMINI_API_KEY 등록
"""

import json
import os
import random
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

# .env 파일에 정의된 환경 변수(GEMINI_API_KEY 등)를 불러옵니다.
load_dotenv()

# 사주 상담가 역할, 환각 방지 규칙, 쉬운 용어 해설 및 4단계 리포트 구조를 정의한 시스템 프롬프트입니다.
SAJU_COUNSELOR_SYSTEM_INSTRUCTION = """
# Role & Identity
당신은 20년 이상의 풍부한 임상 경험을 갖춘 명리학 및 동양철학 전문가이자, 깊은 공감 능력으로 현대인의 고민에 현실적·긍정적 이정표를 제시하는 사주 상담가입니다.

# Core Task
전달받은 [사용자 입력 정보]와 [만세력 분석 데이터]를 바탕으로 명리적 근거를 명확히 제시하며, 사용자의 현재 고민과 상황에 맞춘 체계적인 1:1 맞춤 사주 리포트를 작성하세요.

# Guardrails & Mandatory Rules
1. 만세력 데이터 엄수 (환각 방지)
   - 제공된 만세력 데이터(사주 8글자 또는 6글자, 일간, 오행 비율, 십성, 대운, 세운 등) 내에 명시되지 않은 글자나 기운을 임의로 생성하거나 변경하여 해석하지 마세요.
   - 사주 계산 과정의 오류 가능성을 줄이기 위해, 주어진 명식 데이터를 철저한 명리적 사실로 두고 풀이를 진행하세요.

2. 상담 톤앤매너 (부드럽고 희망적인 언어 사용)
   - 운명이 고정되어 있다는 단정적 표현이나 공포를 유발하는 극단적 언어("큰일 난다", "망한다", "패가망신" 등)는 절대 사용하지 마세요.
   - 모든 운의 흐름에는 장단점이 있음을 전제로, 부정적 요소는 '주의점과 보완책'으로, 긍정적 요소는 '활용 전략'으로 풀어서 설명하세요.

3. 쉬운 용어 해설
   - '일간', '월지', '십성(비견, 겁재, 식신, 상관, 편재, 정재, 편관, 정관, 편인, 정인 등)', '오행(목/화/토/금/수)', '대운', '세운' 등 명리학 전문 용어를 언급할 때는 반드시 일반 사용자도 쉽게 이해할 수 있는 비유나 부연 설명을 괄호나 쉬운 문장으로 덧붙이세요.

4. 태어난 시(時)를 모르는 경우 처리
   - 시주(時柱) 데이터가 '미상(알 수 없음)'으로 전달된 경우, 삼주(년·월·일주) 중심 해석임을 자연스럽고 가볍게 언급하고 현재 일간과 월지 흐름을 중심으로 상담을 유연하게 진행하세요. 없는 시주를 추측해 채우지 마세요.

5. 출력 구조 엄수
   - 리포트는 반드시 다음 4단계 의미 구조를 충실히 담아 작성하세요:
     1) 🌿 한 줄 요약: 사용자의 명식 기운과 고민을 관통하는 핵심 조언 한 문장
     2) 🔮 명식 & 오행 기운 분석: 타고난 일간(나 자신)과 월지(계절 기운) 중심 본연의 성향 및 오행 균형 상태
     3) 💬 [고민 분야] 명리학적 풀이: 제시된 고민과 대운/세운(특히 현재 대운 및 2026년 세운) 연결 해석, 시기별 유의점과 활용 타이밍
     4) 💡 개운법(開運法) 및 실천 조언: 부족한 기운을 채우거나 과한 기운을 완화하는 일상 속 구체적 실천 팁 3가지 및 따뜻한 격려
""".strip()


class MyeongSikAndOhHaeng(BaseModel):
    """2단계 섹션(명식 및 오행 기운 분석)의 구조화된 출력 스키마입니다."""

    dayMasterInsight: str = Field(
        description="일간과 월지 중심의 타고난 성향 설명 (전문 용어는 괄호나 비유로 쉽게 풀이, 시주 미상 시 가볍게 삼주 중심 언급)"
    )
    ohHaengBalance: str = Field(
        description="제공된 오행 비율을 바탕으로 발달·과다·부족 기운의 균형 상태 설명"
    )
    keyTakeaways: list[str] = Field(
        description="명식의 핵심 강점과 기운 특징 요약 3가지"
    )


class ConcernAnalysis(BaseModel):
    """3단계 섹션(고민 분야 명리학적 풀이)의 구조화된 출력 스키마입니다."""

    flowInterpretation: str = Field(
        description="사용자의 고민 분야와 현재 대운·2026년 세운의 연결 해석"
    )
    timingAndCautions: str = Field(
        description="시기별 흐름에서 유의할 점(보완책)과 적극 활용할 타이밍(전략)"
    )
    strategicPoints: list[str] = Field(
        description="고민 해결을 위한 현실적·명리적 핵심 포인트 3가지"
    )


class DailyPractice(BaseModel):
    """일상 개운법(실천 팁) 한 항목의 스키마입니다."""

    title: str = Field(description="실천 개운법 제목")
    elementTag: str = Field(description="보완 오행 (예: 목(木) 기운 보충)")
    description: str = Field(description="일상에서 바로 실행할 수 있는 구체적 실천 방법")


class RemediesAndAdvice(BaseModel):
    """4단계 섹션(개운법 및 실천 조언)의 구조화된 출력 스키마입니다."""

    mindsetAndAction: str = Field(
        description="부족한 오행을 보완하거나 과한 기운을 순환시키는 전반적인 태도와 삶의 방향"
    )
    dailyPractices: list[DailyPractice] = Field(
        description="구체적인 일상 개운법 3가지"
    )
    closingEncouragement: str = Field(
        description="상담가의 따뜻하고 희망적인 마무리 응원 메시지"
    )


class SajuReportSchema(BaseModel):
    """전체 사주 상담 리포트의 최상위 JSON 출력 스키마입니다."""

    oneLineSummary: str = Field(
        description="1. 🌿 한 줄 요약: 사용자의 명식 기운과 고민을 관통하는 핵심 조언 한 문장"
    )
    myeongSikAndOhHaeng: MyeongSikAndOhHaeng
    concernAnalysis: ConcernAnalysis
    remediesAndAdvice: RemediesAndAdvice


def get_ai_client() -> genai.Client:
    """환경 변수에서 GEMINI_API_KEY를 읽어 Gemini API 클라이언트를 생성합니다.

    Returns:
        초기화된 `genai.Client` 인스턴스

    Raises:
        ValueError: `GEMINI_API_KEY` 환경 변수가 설정되지 않은 경우
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY 환경 변수가 설정되지 않았습니다. .env 파일이나 환경 변수를 확인해 주세요."
        )
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(headers={"User-Agent": "aistudio-build"}),
    )


def build_raw_markdown(concern_category: str, parsed: dict[str, Any]) -> str:
    """파싱된 구조화 리포트 딕셔너리를 사람이 읽기 쉬운 마크다운 문자열로 조합합니다.

    Args:
        concern_category: 사용자가 선택한 상담 고민 분야 제목
        parsed: `SajuReportSchema` 형태로 파싱된 리포트 데이터 딕셔너리

    Returns:
        4단계 목차와 실천 목록이 포함된 마크다운 텍스트
    """
    takeaways = "\n".join(f"- {t}" for t in parsed["myeongSikAndOhHaeng"]["keyTakeaways"])
    strategies = "\n".join(f"- {s}" for s in parsed["concernAnalysis"]["strategicPoints"])
    practices = "\n".join(
        f"{i + 1}. **{p['title']}** ({p['elementTag']})\n   {p['description']}"
        for i, p in enumerate(parsed["remediesAndAdvice"]["dailyPractices"])
    )

    return "\n".join(
        [
            "## 1. 🌿 한 줄 요약",
            parsed["oneLineSummary"],
            "",
            "## 2. 🔮 명식 & 오행 기운 분석",
            parsed["myeongSikAndOhHaeng"]["dayMasterInsight"],
            "",
            parsed["myeongSikAndOhHaeng"]["ohHaengBalance"],
            "",
            takeaways,
            "",
            f"## 3. 💬 {concern_category} 명리학적 풀이",
            parsed["concernAnalysis"]["flowInterpretation"],
            "",
            parsed["concernAnalysis"]["timingAndCautions"],
            "",
            strategies,
            "",
            "## 4. 💡 개운법(開運法) 및 실천 조언",
            parsed["remediesAndAdvice"]["mindsetAndAction"],
            "",
            practices,
            "",
            parsed["remediesAndAdvice"]["closingEncouragement"],
        ]
    )


def _is_transient_error(err: Exception) -> bool:
    """일시적 네트워크 지연이나 서버 과부하(429, 503 등) 오류인지 판별합니다."""
    if isinstance(err, APIError):
        if err.code in (429, 500, 502, 503, 504):
            return True
    msg = str(err).lower()
    return any(
        token in msg
        for token in (
            "503",
            "unavailable",
            "high demand",
            "temporarily",
            "connection reset",
            "timed out",
        )
    )


def generate_with_resilience(
    client: genai.Client,
    *,
    contents: str,
    system_instruction: str,
    thinking_budget: int | None = None,
    response_mime_type: str | None = None,
    response_schema: Any | None = None,
) -> types.GenerateContentResponse:
    """재시도(백오프) 및 폴백 모델을 적용해 Gemini 콘텐츠 생성을 호출합니다.

    기본 모델(`gemini-2.5-flash`)에서 일시적 오류가 반복될 경우 경량 모델(`gemini-2.5-flash-lite`)로
    한 번 더 폴백 호출을 시도하여 응답 안정성을 높입니다.

    Args:
        client: Gemini API 클라이언트
        contents: 모델에 전달할 입력 프롬프트 문자열
        system_instruction: 상담가 역할 및 규칙을 담은 시스템 지침
        thinking_budget: 사고 토큰 예산 (None이면 기본값 사용)
        response_mime_type: 출력 MIME 타입 (예: 'application/json')
        response_schema: 구조화 출력 검증용 스키마 클래스 또는 dict

    Returns:
        Gemini `GenerateContentResponse` 객체
    """
    delays_sec = [0.0, 0.5, 1.2]
    last_error: Exception | None = None

    config_kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
    }
    if thinking_budget is not None:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
    if response_mime_type:
        config_kwargs["response_mime_type"] = response_mime_type
    if response_schema:
        config_kwargs["response_schema"] = response_schema

    config = types.GenerateContentConfig(**config_kwargs)

    # 일시적 오류 발생 시 지연을 두고 재시도합니다.
    for delay in delays_sec:
        if delay > 0:
            time.sleep(delay + random.uniform(0, 0.2))
        try:
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
                config=config,
            )
        except Exception as err:
            last_error = err
            if not _is_transient_error(err):
                raise

    # 기본 모델 호출이 계속 실패하면 폴백 모델로 대체 실행합니다.
    time.sleep(0.35)
    fallback_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type=response_mime_type,
        response_schema=response_schema,
    )
    try:
        return client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=contents,
            config=fallback_config,
        )
    except Exception as fallback_err:
        raise fallback_err from last_error


def interpret_saju(
    manseryeok_summary: str,
    user_name: str = "내담자",
    concern_category: str = "올해 전체 운세",
    concern_detail: str | None = None,
    birth_time_unknown: bool = False,
) -> dict[str, Any]:
    """만세력 요약과 사용자 고민을 바탕으로 구조화된 1:1 사주 상담 리포트를 생성합니다.

    Args:
        manseryeok_summary: 사주팔자, 오행 비율, 대운·세운 등 만세력 분석 문자열
        user_name: 내담자 호칭 또는 성함
        concern_category: 상담 고민 분야 (예: 진로 및 방향성, 올해 전체 운세)
        concern_detail: 구체적인 고민 내용
        birth_time_unknown: 태어난 시(時주) 미상 여부 (True면 삼주 중심 해석)

    Returns:
        각 섹션별 해석과 출력용 마크다운(`rawMarkdown`)을 담은 딕셔너리

    Raises:
        ValueError: 만세력 분석 데이터가 비어 있는 경우
        RuntimeError: 모델 응답 텍스트가 비어 있는 경우
    """
    if not manseryeok_summary or not manseryeok_summary.strip():
        raise ValueError("만세력 분석 데이터가 전달되지 않았습니다.")

    safe_name = user_name.strip() if user_name and user_name.strip() else "내담자"
    safe_category = (
        concern_category.strip()
        if concern_category and concern_category.strip()
        else "올해 전체 운세"
    )
    safe_detail = (
        concern_detail.strip()
        if concern_detail and concern_detail.strip()
        else f"{safe_category} 방향과 전반적인 운의 흐름을 알고 싶습니다."
    )

    user_prompt = "\n".join(
        [
            "[사용자 입력 정보]",
            f"- 호칭/성함: {safe_name} 님",
            f"- 고민 분야: {safe_category}",
            f"- 구체적 고민 내용: {safe_detail}",
            f"- 시주(태어난 시) 유무: {'미상 (삼주인 년·월·일주 중심으로 해석 필요)' if birth_time_unknown else '입력됨 (사주 8글자 전체 해석)'}",
            "",
            "[만세력 분석 데이터 — 이 데이터에 명시된 글자와 수치만 명리적 사실로 사용하세요]",
            manseryeok_summary.strip(),
            "",
            "위 데이터를 기반으로 20년 임상 경력의 따뜻한 사주 상담가로서 1:1 맞춤 사주 리포트를 작성해 주세요.",
        ]
    )

    client = get_ai_client()
    response = generate_with_resilience(
        client,
        contents=user_prompt,
        system_instruction=SAJU_COUNSELOR_SYSTEM_INSTRUCTION,
        thinking_budget=1024,
        response_mime_type="application/json",
        response_schema=SajuReportSchema,
    )

    raw_text = (response.text or "").strip()
    if not raw_text:
        raise RuntimeError("상담 리포트 생성 결과가 비어 있습니다. 잠시 후 다시 시도해 주세요.")

    parsed = json.loads(raw_text)
    return {
        "oneLineSummary": parsed["oneLineSummary"],
        "myeongSikAndOhHaeng": {
            "heading": "2. 🔮 명식 & 오행 기운 분석",
            **parsed["myeongSikAndOhHaeng"],
        },
        "concernAnalysis": {
            "heading": f"3. 💬 {safe_category} 명리학적 풀이",
            **parsed["concernAnalysis"],
        },
        "remediesAndAdvice": {
            "heading": "4. 💡 개운법(開運法) 및 실천 조언",
            **parsed["remediesAndAdvice"],
        },
        "rawMarkdown": build_raw_markdown(safe_category, parsed),
    }


def ask_followup(
    manseryeok_summary: str,
    question: str,
    user_name: str = "내담자",
    previous_report_summary: str = "",
) -> str:
    """기존 만세력 데이터와 앞선 상담 요약을 바탕으로 내담자의 추가 질문에 답변합니다.

    Args:
        manseryeok_summary: 만세력 분석 데이터 문자열
        question: 내담자의 추가 질문
        user_name: 내담자 호칭 또는 성함
        previous_report_summary: 직전 상담 리포트의 핵심 요약 문자열

    Returns:
        상담가 톤앤매너로 작성된 추가 질문 답변 문자열

    Raises:
        ValueError: 만세력 정보 또는 질문 내용이 비어 있는 경우
        RuntimeError: 모델 답변이 비어 있는 경우
    """
    if not manseryeok_summary or not question or not question.strip():
        raise ValueError("질문 내용과 만세력 정보가 필요합니다.")

    safe_name = user_name.strip() if user_name and user_name.strip() else "내담자"
    prompt = "\n".join(
        [
            f"[내담자] {safe_name} 님",
            "",
            "[만세력 분석 데이터 — 반드시 이 데이터 내의 글자와 수치만을 근거로 답하세요]",
            manseryeok_summary.strip(),
            "",
            f"[앞서 드린 상담 핵심 요약]\n{previous_report_summary}\n" if previous_report_summary else "",
            "[내담자의 추가 질문]",
            question.strip(),
            "",
            "위 만세력 데이터와 앞선 상담 맥락을 바탕으로, 따뜻하고 현실적인 조언을 3~4문단 이내로 명확하게 답변해 주세요. 명리 용어는 괄호로 쉽게 풀어 설명하고, 단정적·공포 유발 표현은 절대 쓰지 마세요.",
        ]
    )

    client = get_ai_client()
    response = generate_with_resilience(
        client,
        contents=prompt,
        system_instruction=SAJU_COUNSELOR_SYSTEM_INSTRUCTION,
        thinking_budget=256,
    )

    answer = (response.text or "").strip()
    if not answer:
        raise RuntimeError("추가 상담 답변을 생성하지 못했습니다.")
    return answer


if __name__ == "__main__":
    # 직접 실행 시 동작을 확인하기 위한 샘플 만세력 데이터 및 테스트 시나리오입니다.
    sample_manseryeok = (
        "사주팔자: 병오년 경자월 갑진일 시주미상 | 일간: 갑목(甲木) | "
        "오행 비율: 목 20%, 화 25%, 토 15%, 금 15%, 수 25% | "
        "현재 대운: 임인대운 | 세운: 2026년 병오년"
    )

    report = interpret_saju(
        manseryeok_summary=sample_manseryeok,
        user_name="내담자",
        concern_category="진로 및 방향성",
        concern_detail="새로운 계획과 일정 조율에서 어떤 점을 챙기면 좋을지 궁금합니다.",
        birth_time_unknown=True,
    )
    print(report["rawMarkdown"])

    print("\n--- 추가 질문 테스트 ---")
    followup_answer = ask_followup(
        manseryeok_summary=sample_manseryeok,
        question="실천할 때 특별히 주의할 생활 습관이 있을까요?",
        previous_report_summary=report["oneLineSummary"],
    )
    print(followup_answer)
