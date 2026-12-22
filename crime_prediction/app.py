"""지역별 범죄 발생 건수 예측 CLI (2026년).
train.py로 생성한 모델과 병합 CSV가 필요합니다.
"""
from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "crime_ml_2021_2025.csv"
MODEL_PATH = ROOT / "outputs" / "crime_model_2026.joblib"
YEAR = 2026
TARGET = "범죄발생건수"
FEATURES = ["연도", "전년도발생건수", "2년전발생건수",
            "지역", "범죄대분류", "범죄중분류"]


def choose(label, options):
    """번호, 정확한 이름 또는 검색어로 항목 선택. 0은 취소."""
    options = sorted(set(options))
    while True:
        print(f"\n{label}")
        for i, item in enumerate(options, 1):
            print(f"{i:2d}. {item}", end="    ")
            if i % 4 == 0:
                print()
        print()
        answer = input("번호 또는 이름 입력 (0: 취소): ").strip()
        if answer == "0":
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        if answer in options:
            return answer
        matches = [s for s in options if answer and answer in s]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print("검색 결과:", ", ".join(matches))
        else:
            print("목록에 있는 항목을 입력해 주세요.")


def select_region(data, exclude=None):
    return choose("지역 선택", [r for r in data["지역"].unique() if r != exclude])


def select_crime(data):
    major = choose("범죄 대분류 선택", data["범죄대분류"].unique())
    if major is None:
        return None
    minor = choose("범죄 중분류 선택",
                   data.loc[data["범죄대분류"] == major, "범죄중분류"].unique())
    return None if minor is None else (major, minor)


def forecast(data, model, region, major, minor):
    """2024년과 2025년 실제 건수로 2026년을 예측한다."""
    group = data[(data["지역"] == region) &
                 (data["범죄대분류"] == major) &
                 (data["범죄중분류"] == minor)]
    previous = group.loc[group["연도"] == YEAR - 1, TARGET]
    earlier = group.loc[group["연도"] == YEAR - 2, TARGET]
    if len(previous) != 1 or len(earlier) != 1:
        raise ValueError("해당 지역과 범죄 유형의 과거 자료가 없거나 중복되었습니다.")
    last, two_years = int(previous.iloc[0]), int(earlier.iloc[0])
    X = pd.DataFrame([{
        "연도": YEAR, "전년도발생건수": last, "2년전발생건수": two_years,
        "지역": region, "범죄대분류": major, "범죄중분류": minor
    }], columns=FEATURES)
    prediction = max(0.0, float(model.predict(X)[0]))
    return prediction, last, two_years


def feature1(data, model):
    region = select_region(data)
    if region is None:
        return
    crime = select_crime(data)
    if crime is None:
        return
    predicted, last, earlier = forecast(data, model, region, *crime)
    print(f"\n[{region} / {crime[1]}]")
    print(f"2024년 실제: {earlier:,}건")
    print(f"2025년 실제: {last:,}건")
    print(f"{YEAR}년 예상: 약 {predicted:,.0f}건 (모델 예측값)")


def feature2(data, model):
    first = select_region(data)
    if first is None:
        return
    second = select_region(data, exclude=first)
    if second is None:
        return
    crime = select_crime(data)
    if crime is None:
        return
    a, *_ = forecast(data, model, first, *crime)
    b, *_ = forecast(data, model, second, *crime)
    print(f"\n[{YEAR}년 {crime[1]} 예상 발생 건수 비교]")
    print(f"{first}: 약 {a:,.0f}건")
    print(f"{second}: 약 {b:,.0f}건")
    print(f"예측 건수 차이: 약 {abs(a-b):,.0f}건")
    print("인구수 등이 반영되지 않아 이 차이로 지역의 안전도를 판단할 수 없습니다.")


def feature3(data, model):
    region = select_region(data)
    if region is None:
        return
    crime = select_crime(data)
    if crime is None:
        return
    predicted, last, earlier = forecast(data, model, region, *crime)
    difference = predicted - last
    print(f"\n[{region} / {crime[1]} / 발생 건수 증감 예측]")
    print(f"2024년 실제: {earlier:,}건")
    print(f"2025년 실제: {last:,}건")
    print(f"{YEAR}년 예상: 약 {predicted:,.0f}건")
    print(f"2025년 대비 예상 증감: {difference:+,.0f}건")
    if last == 0:
        print("2025년 발생 건수가 0이므로 증감률(%)을 계산할 수 없습니다.")
    else:
        print(f"예상 증감률: {difference / last * 100:+.1f}%")


def main():
    if not DATA_PATH.is_file() or not MODEL_PATH.is_file():
        print("병합 CSV 또는 모델 파일이 없습니다. 같은 프로젝트 폴더에서 train.py를 먼저 실행하세요.")
        return
    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    model = joblib.load(MODEL_PATH)
    print("경찰청 통계 기반 2026년 범죄 발생 건수 예측")
    print("예측은 통계적 추정이며 개인의 위험도 또는 지역 안전도를 보장하지 않습니다.")
    while True:
        print("\n===== 메뉴 =====")
        print("1. 지역별 범죄 발생 건수 예측")
        print("2. 두 지역의 예상 발생 건수 비교")
        print("3. 전년 대비 발생 건수 증감률 예측")
        print("0. 종료")
        choice = input("메뉴 번호: ").strip()
        if choice == "0":
            print("프로그램을 종료합니다.")
            break
        actions = {"1": feature1, "2": feature2, "3": feature3}
        if choice not in actions:
            print("올바른 메뉴 번호를 입력해 주세요.")
            continue
        try:
            actions[choice](data, model)
        except ValueError as error:
            print(f"예측할 수 없습니다: {error}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n프로그램을 종료합니다.")